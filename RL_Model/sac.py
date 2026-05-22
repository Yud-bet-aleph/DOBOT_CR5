import numpy as np
import torch as th
import torch.nn.functional as F
from gym import spaces
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import get_parameters_by_name, polyak_update
from stable_baselines3.sac.policies import MlpPolicy, CnnPolicy, MultiInputPolicy, SACPolicy


class SAC(OffPolicyAlgorithm):
    """
    Soft Actor-Critic (SAC) 算法实现类，基于最大熵强化学习，结合策略优化和双价值估计。

    参数与说明直接写在 __init__ 中，具体请看函数定义处注释。
    """

    # 策略映射，字符串名称对应策略类，方便外部调用时传入字符串选择网络结构
    policy_aliases = {
        "MlpPolicy": MlpPolicy,
        "CnnPolicy": CnnPolicy,
        "MultiInputPolicy": MultiInputPolicy,
    }
    # 类属性，SAC只支持连续的动作空间，Box空间表示动作是连续的向量
    supported_action_spaces = (spaces.Box,)

    def __init__(
            self,
            policy,  # 策略网络类型或自定义策略类，建议使用"MlpPolicy"
            env,  # 训练环境实例或注册名称字符串
            learning_rate=3e-4,  # 优化器学习率（相同学习率用于actor和critic）
            buffer_size=1000000,  # 经验回放缓冲区大小（可调整）
            learning_starts=100,  # 采集多少步数据后开始训练
            batch_size=256,  # 训练时每个小批量样本数
            tau=0.005,  # 目标网络软更新系数，Polyak平均参数
            gamma=0.99,  # 奖励折扣因子，范围0~1
            train_freq=1,  # 每多少步调用train函数进行更新
            gradient_steps=1,  # 每次更新中梯度下降步数
            action_noise=None,  # 动作噪声，SAC一般不使用可留None
            replay_buffer_class=None,  # 自定义经验回放类，通常不用改
            replay_buffer_kwargs=None,  # 经验回放额外构造参数（字典）
            optimize_memory_usage=False,  # 是否启用内存优化的经验缓冲
            ent_coef="auto",  # 熵系数，float数值或"auto"自动调节
            target_update_interval=1,  # 每几个训练步软更新一次目标网络
            target_entropy="auto",  # 目标熵值，"auto"自动推断
            use_sde=False,  # 是否使用状态依赖探索(noise)
            sde_sample_freq=-1,  # SDE噪声采样频率，默认-1为rollout开始
            use_sde_at_warmup=False,  # 热身阶段是否使用SDE噪声
            tensorboard_log=None,  # tensorboard日志保存路径
            policy_kwargs=None,  # 策略网络参数字典
            verbose=1,  # 日志等级，0无日志，1简要，2详细
            seed=None,  # 随机种子
            device="auto",  # torch设备("cpu","cuda",或"auto")
            _init_setup_model=True  # 是否构建时初始化模型
    ):
        # 调用父类初始化函数，传入上述参数
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            action_noise=action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            optimize_memory_usage=optimize_memory_usage,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            seed=seed,
            device=device,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            support_multi_env=True, # 可以同时与多个环境实例并行交互，加速数据收集。
        )

        # 熵正则化系数（alpha）
        self.ent_coef = ent_coef

        # 目标熵值
        self.target_entropy = target_entropy

        # 目标网络软更新间隔
        self.target_update_interval = int(target_update_interval)

        # 用于存储log形式的熵系数以便自动调整
        self.log_ent_coef = None

        # 熵系数优化器
        self.ent_coef_optimizer = None

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self):
        """创建策略网络、双Q网络、目标Q网络和自动调节熵系数相关变量。"""
        # 父类构建策略和Critic网络以及ReplayBuffer
        super()._setup_model()

        # 创建便捷别名，方便访问actor、critic对象
        self._create_aliases()

        # 获取Critic和目标Critic中批归一化算子参数（均值和方差），用于复制
        self.batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])

        # 设置目标熵，自动或手动
        if self.target_entropy == "auto":
            # 目标熵默认设置为负动作空间维度
            self.target_entropy = -np.prod(self.env.action_space.shape).astype(np.float32)
        else:
            self.target_entropy = float(self.target_entropy)

        # 如果设置自动熵调节，则初始化log_ent_coef及其优化器
        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])

            assert init_value > 0.0, "熵系数初始值必须大于0"
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            # 固定熵系数转换成张量
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

    def _create_aliases(self):
        """创建便捷的网络引用变量"""
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target

    def train(self, gradient_steps, batch_size=64):
        """
        执行gradient_steps*batch_size的训练更新，包括actor、critic及熵系数。
        """
        self.policy.set_training_mode(True) # 将策略网络（以及其内部的 actor, critic）设置为训练模式

        # 构造优化器列表
        optimizers = [self.actor.optimizer, self.critic.optimizer]

        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)

        # 根据学习率调度更新优化器学习率
        self._update_learning_rate(optimizers)

        # 统计指标缓存
        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []

        for update_idx in range(gradient_steps):
            # 从经验池采样
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            # 如果用SDE，重置采样噪声
            if self.use_sde:
                self.actor.reset_noise()

            # 策略网络计算动作和对应的log概率
            # actions_pi: 根据当前策略 π(a|s) 采样得到的动作批次,用于计算 Critic 目标值和计算 Actor 损失
            # 采样出的动作 actions_pi 在当前策略下的对数概率密度 (log π(a|s))。对于连续动作，这是高斯分布下的对数概率。
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            # 熵系数损失和更新
            ent_coef_loss = None
            if self.ent_coef_optimizer is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step() # 使用 Adam 优化器根据计算出的梯度更新 self.log_ent_coef 的值,这是自动调节 α 的核心步骤

            # 计算critic的目标值（不进行梯度传播）
            with th.no_grad():
                # 在下一个状态 s_{t+1} 上，使用当前的 Actor 策略采样动作 a_{t+1}并计算动作的对数概率
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                # 调用目标 Critic 网络,将两个Q值在维度1上拼接，得到一个形状为 (batch_size, 2) 的张量
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                # 取两个Q网络估计的最小值。SAC 的关键，用于缓解 Q 值过高估计 (overestimation bias)。
                next_q_min, _ = th.min(next_q_values, dim=1, keepdim=True)

                # target_q = r_t + γ * (1 - done_t) * [min(Q_target(s_{t+1}, a_{t+1})) - α * log π(a_{t+1}|s_{t+1})]
                target_q_values = replay_data.rewards + \
                                  (1 - replay_data.dones) * self.gamma * (
                                              next_q_min - ent_coef * next_log_prob.reshape(-1, 1))

            # 当前critic对replay中的动作估计Q值
            current_q_values = self.critic(replay_data.observations, replay_data.actions)

            # 计算critic损失
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())

            # 优化critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # 计算Actor损失，期望最大化Q - alpha * log_prob
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            actor_losses.append(actor_loss.item())

            # 优化Actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # 定期软更新target网络参数
            if update_idx % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        # 更新训练步数计数器
        self._n_updates += gradient_steps

        # 记录训练相关日志
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))

    def learn(
            self,
            total_timesteps,
            callback=None,
            log_interval=4,
            tb_log_name="SAC",
            reset_num_timesteps=True,
            progress_bar=False,
    ):
        """
        训练主流程接口，负责和环境交互以及调用训练步骤。
        支持回调、日志和进度条。

        参数:
        - total_timesteps: 总训练步数
        - callback: 训练中的callback回调
        - log_interval: 日志记录间隔
        - tb_log_name: TensorBoard日志文件夹名
        - reset_num_timesteps: 是否重置训练步数计数器
        - progress_bar: 是否显示训练进度条

        返回:
            训练完毕后的SAC实例
        """
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self):
        """保存模型时排除的参数名称列表"""
        return super()._excluded_save_params() + ["actor", "critic", "critic_target"]

    def _get_torch_save_params(self):
        """指定PyTorch模型权重及优化器参数保存规则"""
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer"]
        saved_pytorch_variables = []
        if self.ent_coef_optimizer is not None:
            saved_pytorch_variables.append("log_ent_coef")
            state_dicts.append("ent_coef_optimizer")
        else:
            saved_pytorch_variables.append("ent_coef_tensor")
        return state_dicts, saved_pytorch_variables
