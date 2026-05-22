import gymnasium as gym


class GradualRewardWrapper(gym.Wrapper):
    def __init__(self, env, initial_weight=1.0, schedule_factor=0.1, step_interval=50000):
        super().__init__(env)
        self.step_count = 0
        self.weight = initial_weight
        self.schedule_factor = schedule_factor #每step_interval步，权重增加多少
        self.step_interval = step_interval #多少步后权重递增一次

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        ori_reward = info.get('ori_reward', 0)
        face_reward = info.get('face_reward', 0)
        other_reward = float(reward) - (ori_reward + face_reward)

        # 动态递增权重
        if self.step_count % self.step_interval == 0 and self.step_count > 0:
            self.weight += self.schedule_factor
        self.step_count += 1

        reward = other_reward + self.weight * ori_reward + self.weight * face_reward
        return obs, reward, terminated, truncated, info
