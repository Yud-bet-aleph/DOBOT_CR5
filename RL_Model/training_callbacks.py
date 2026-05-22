import os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.results_plotter import load_results, ts2xy

class SaveOnBestTrainingRewardCallback(BaseCallback):
    def __init__(self, check_freq: int, log_dir: str, verbose=1):
        super(SaveOnBestTrainingRewardCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, 'best_model')
        self.best_mean_reward = -np.inf
        self.best_mean_per_step = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # 加载并解析日志
            x, y = ts2xy(load_results(self.log_dir), 'timesteps')
            if len(x) > 0:
                mean_reward = float(np.mean(y[-100:]))
                mean_per_step = float(np.mean(y[-100:] / x[-100:]))

                if self.verbose > 0:
                    print(f"\n训练步数: {self.num_timesteps}")
                    print(f"累计奖励: 历史最佳 {self.best_mean_reward:.2f}, 最近 {mean_reward:.2f}")
                    print(f"单位步奖励: 历史最佳 {self.best_mean_per_step:.4f}, 最近 {mean_per_step:.4f}")

                # 判断是否有改进,任一指标显著提升就保存
                reward_improved = mean_reward > self.best_mean_reward + 1.0 # 设置阈值避免微小波动
                efficiency_improved = mean_per_step > self.best_mean_per_step * 1.05 # 效率提升5%

                if reward_improved or efficiency_improved:
                    # 更新历史最佳
                    self.best_mean_reward = max(self.best_mean_reward, mean_reward)
                    self.best_mean_per_step = max(self.best_mean_per_step, mean_per_step)
                    if self.verbose > 0:
                        print(f"发现更优模型，保存至 {self.save_path}.zip")
                    self.model.save(self.save_path)
        return True
