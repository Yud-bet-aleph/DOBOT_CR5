import time
import os
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList # 增加定期保存回调
from RL_Model.sac import SAC
from RL_Model.training_callbacks import SaveOnBestTrainingRewardCallback
from envs.env import ArmScanGym
from envs.reward_wrapper import GradualRewardWrapper
from stable_baselines3.common.callbacks import BaseCallback

LOG_DIR= "F:/PythonFiles/pythonProject/SRTP/DOBOT_CR5/sac_results"
CALLback_STEPS = int(1e4) # 回调步数
TOTAL_TIMESTEPS = int(2*1e6) # 训练的最大步数

class ReplayBufferCheckpointCallback(BaseCallback):
    def __init__(self, save_freq, save_path, verbose=0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path

    def _on_step(self):
        # n_calls就是累计训练的step数
        if self.n_calls % self.save_freq == 0 and self.n_calls > 0:
            self.model.save_replay_buffer(self.save_path)  # noqa
            if self.verbose > 0:
                print(f"Replay_buffer 保存到 {self.save_path} at step {self.n_calls}")
        return True

def train_sac(env, log_dir=LOG_DIR):
    start_time = time.time()
    # 使用 Monitor 包装环境，将训练数据写入日志路径
    env = Monitor(env, f"{log_dir}/monitor.csv")
    # 检查是否存在保存的模型
    # save_path = f"{log_dir}/best_model.zip"
    # print(f"检查模型路径: {save_path}")
    # print(f"绝对路径: {os.path.abspath(save_path)}")
    # print(f"路径是否存在: {os.path.exists(save_path)}")
    # if os.path.exists(save_path):
    #     print("找到保存的模型，继续训练...")
    #     # 用渐进式wrapper包装环境
    #     env = GradualRewardWrapper(env, initial_weight=2.0)  # 环境包装机制
    #     model = SAC.load(save_path, env=env)
    #     print(f"从 {save_path} 恢复模型")
    # else:
    #     print("没有找到保存的模型，从头开始训练...")
    #     # 创建新模型
    #     model = SAC(policy="MlpPolicy",
    #                 env=env,
    #                 learning_rate=3e-4,
    #                 buffer_size=1_000_000,
    #                 learning_starts=100,
    #                 batch_size=100,
    #                 tau=0.005,  # 目标网络软更新系数，影响训练稳定性
    #                 gamma=0.99,  # 折扣因子，影响远期奖励权重
    #                 train_freq=10,  # 每多少步调用train函数进行更新
    #                 gradient_steps=10,  # 每次更新中梯度下降步数
    #                 target_update_interval=2,  # 每几个训练步软更新一次目标网络
    #                 device="auto",
    #                 ent_coef=0.05,
    #                 target_entropy=-6,
    #                 verbose=1  # 日志等级，0无日志，1简要，2详细
    #                 )
    #     model.ent_coef_optimizer = None  # 禁用自动调节
    #     model.load_replay_buffer(f"{log_dir}/replay_buffer.pkl") # 加载经验池

    model = SAC(policy="MlpPolicy",
                env=env,
                learning_rate=1e-3,
                buffer_size=1_000_000,
                learning_starts=100,
                batch_size=100,
                tau=0.005,  # 目标网络软更新系数，影响训练稳定性
                gamma=0.99,  # 折扣因子，影响远期奖励权重
                train_freq=10,  # 每多少步调用train函数进行更新
                gradient_steps=10,  # 每次更新中梯度下降步数
                target_update_interval=2,  # 每几个训练步软更新一次目标网络
                device="auto",
                ent_coef="auto_1",
                target_entropy=-6,
                verbose=1  # 日志等级，0无日志，1简要，2详细
                )


    # 定义回调——每x万步检查一次奖励表现并保存最优模型
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,  # 每50,000步保存一次
        save_path=f"{log_dir}/checkpoints/",
        name_prefix="sac_checkpoint"
    )
    replay_cb = ReplayBufferCheckpointCallback(
        save_freq=50000,
        save_path=os.path.join(log_dir, "replay_buffer.pkl"),
        verbose=1
    )
    # 组合多个回调
    callback_list = CallbackList([
        replay_cb,
        SaveOnBestTrainingRewardCallback(CALLback_STEPS, log_dir),
        checkpoint_callback
    ])

    model.learn(TOTAL_TIMESTEPS, callback=callback_list)
    model.save_replay_buffer(f"{log_dir}/replay_buffer_final.pkl")
    model.save(f"{log_dir}/last_model.zip")
    print(f"total train time: {time.time() - start_time}")


#def train_ddpg(envs, log_dir="./logs/ddpg"):
#    start_time = time.time()
#    envs = Monitor(envs, f"{log_dir}/monitor.csv")
#    model = DDPG("MlpPolicy",
#                 envs,
#                 learning_rate=1e-3,
#                 buffer_size=1_000_000,
#                 learning_starts=100,
#                 batch_size=100,
#                 tau=0.005,
#                gamma=0.99,
#               action_noise=NormalActionNoise(np.zeros(envs.action_space.shape[0]),
#                                             np.ones(envs.action_space.shape[0]) * 0.1),
#                 device='cuda:0',
#                 verbose=1)
#    callback = SaveOnBestTrainingRewardCallback(int(1e4), log_dir)
#    model.learn(total_timesteps=int(2e6), callback=callback)
#    model.save(f"{log_dir}/last_model.zip")
#    print(f"total train time: {time.time() - start_time}")


#def train_td3(envs, log_dir="./logs/td3"):
#    start_time = time.time()
#    envs = Monitor(envs, f"{log_dir}/monitor.csv")
#    model = TD3("MlpPolicy",
#                envs,
#                learning_rate=1e-3,
#                buffer_size=1_000_000,
#               learning_starts=100,
#                batch_size=100,
#                tau=0.005,
#                gamma=0.99,
#                action_noise=NormalActionNoise(np.zeros(envs.action_space.shape[0]),
#                                               np.ones(envs.action_space.shape[0]) * 0.1),
#                device='cuda:0',
#                verbose=1)
#    callback = SaveOnBestTrainingRewardCallback(int(1e4), log_dir)
#    model.learn(total_timesteps=int(2e6), callback=callback)
#    model.save(f"{log_dir}/last_model.zip")
#    print(f"total train time: {time.time() - start_time}")


if __name__ == '__main__':
    train_env = ArmScanGym(is_render=False, desired_pitch= 0)
    train_sac(train_env)
    # train_ddpg(train_env)
    # train_td3(train_env)