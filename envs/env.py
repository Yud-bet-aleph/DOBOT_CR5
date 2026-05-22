import time
import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from sympy.abc import delta

from SRTP.DOBOT_CR5.envs.collision_detection import CollisionDetector
from scipy.interpolate import interp1d
# from envs.camera import Camera

URDF_FILENAME = "F:/PythonFiles/pythonProject/SRTP/DOBOT_CR5/URDF/AGV_dobot_cr5.urdf"
DEFAULT_POSITION = [-0.1, -0.25, 0]
INIT_MOTOR_POS = [-1, 0.0, 0.0, 0.0, 0.0, 0.0]  # 各关节初始角度
INIT_JOINT_NOISE = 0.2 # 每个关节角度随机±0.2rad
INIT_EE_POS = np.array([0.3241, -0.0246,  1.298])  # 末端执行器初始位置
MAX_GRASP_ENTRY_LIMIT = 2

class ArmScanGym(gym.Env):
    def __init__(self, target_info=None, is_render=True, is_train=True,desired_pitch = -np.pi/2):
        """
        :param target_info:
            (target_initial_position, target_length_x, target_length_y)
        """
        self.target_info = target_info
        self.bullet_client = p.connect(p.GUI if is_render else p.DIRECT)  # 根据 is_render 选择 GUI/DIRECT 模式
        self.is_render = is_render
        self.is_train = is_train
        self.dt = 0.1
        self.desired_pitch = desired_pitch
        self.obstacles_ids = []
        self.goods_ids = []
        self.collision_detector = None

        self._build_sim()  # 构建仿真环境
        self.episode_count = 0

        # joint min: [-np.pi, -np.pi, -2.9, -2.] 、 joint max: [np.pi, 0., 2.9, 2.]
        # 定义动作空间(6关节+1夹爪开闭)和 观测空间（26 维：末端位置、目标偏差、关节角度、速度,夹爪开口方向与目标连线夹角等）
        self.action_space = gym.spaces.Box(-1., 1., shape=(7,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-1., 1., shape=(26,), dtype=np.float32)

        self.target_goods_id = None  # 当前目标货物的ID
        self.prev_action = None
        self.reset_time = 0
        self.target_removed = False  # 标记目标是否已被移除

        # 新增：任务状态管理
        self.task_phase = "start"  # 任务阶段：start->approach(接近) -> grasp(抓取) -> complete(完成)
        self.position_reached_steps = 0  # 在目标位置保持的步数
        self.required_stay_steps = 10  # 需要在目标位置保持的步数
        self.grasp_executed = False  # 是否已执行抓取
        self.prev_phase = None #记录上一步的阶段
        self.was_at_target = False # 曾经是否在目标位置附件，用于回退惩罚
        self.phase_reward_history = {
            "approach": False,
            "grasp": False,
            "complete": False
        }
        # 任务滞留相关计数器及阈值
        self.grasp_entry_count = 0
        self.grasp_steps = 0

    # if not is_train:
    # self.camera = Camera(INIT_EE_POS, p.getQuaternionFromEuler([0, -np.pi / 2, 0.]))

    def _get_gripper_plane_normal(self):
        # 选取任一夹爪连杆，比如以左指尖链接为基准
        link_index = self.link_name_dict['left_finger']
        # 获取世界坐标系下该连杆的姿态四元数
        quat = p.getLinkState(self.robot_body, link_index)[1]
        # 在该连杆本地坐标系中，定义张口平面的法向
        local_normal = [0.0, 0.0, 1.0]
        # 将本地法向旋转到世界坐标系
        world_normal = p.rotateVector(quat, local_normal)
        world_normal = np.array(world_normal)
        return world_normal / (np.linalg.norm(world_normal) + 1e-8)

    def get_obs(self):
        """读取当前仿真状态，打包成神经网络需要的观测向量"""
        # 使用夹爪中心位置
        left_pos = p.getLinkState(self.robot_body, self.link_name_dict['left_finger'])[0]
        right_pos = p.getLinkState(self.robot_body, self.link_name_dict['right_finger'])[0]
        ee_pos = np.array([(left_pos[i] + right_pos[i]) / 2 for i in range(3)])

        # 姿态使用末端转轴
        ee_ori_quat = p.getLinkState(self.robot_body, self.link_name_dict['link6_j6'])[1]
        ee_ori = p.getEulerFromQuaternion(ee_ori_quat)

        tar_pos = np.copy(self.target_ee_position)
        tar_ee_pos = tar_pos - ee_pos #偏差

        joint_pos = self.get_joint_position()
        joint_vel = self.get_joint_velocity()

        # 修正夹爪状态计算（使用关节状态而非链接状态）
        left_ang = p.getJointState(self.robot_body, self.gripper_joints[0])[0]
        right_ang = p.getJointState(self.robot_body, self.gripper_joints[1])[0]
        grip_state = 0.5 * (left_ang - right_ang)  # 两指平均开度

        # 添加任务阶段信息
        phase_encoding = {
            "approach": [1, 0, 0],
            "grasp": [0, 1, 0],
            "complete": [0, 0, 1]
        }
        phase_info = phase_encoding.get(self.task_phase, [0, 0, 0])

        # 计算抓取平面对齐度(抓取平面法向和目标物体与夹爪中心连线)
        plane_normal = self._get_gripper_plane_normal()
        # 夹爪中心
        left_pos = np.array(p.getLinkState(self.robot_body, self.link_name_dict['left_finger'])[0])
        right_pos = np.array(p.getLinkState(self.robot_body, self.link_name_dict['right_finger'])[0])
        center = 0.5 * (left_pos + right_pos)
        # 计算从夹爪中心指向当前目标位置的单位向量
        to_target = self.target_ee_position - center
        to_target /= (np.linalg.norm(to_target) + 1e-8)
        # 对齐度：法向与目标连线垂直时最优
        face_align = 1.0 - abs(np.dot(plane_normal, to_target))

        obs = np.hstack(
            [
                ee_pos,  # 末端位置
                ee_ori, # 欧拉角姿态
                tar_ee_pos,
                joint_pos / (np.pi * 2),
                joint_vel,
                [grip_state], # 夹爪状态
                phase_info,
                [face_align],
            ]
        ).astype(np.float32)
        return obs

    def reset(self, seed=None, options=None):
        """每一集开始时重置机械臂关节角度、随机/固定目标平面、重新生成轨迹和障碍物"""
        time_interval = 3
        self.target_removed = False  # 重置目标移除标记

        # 重置任务状态
        self.task_phase = "start"
        self.position_reached_steps = 0
        self.grasp_executed = False
        self.target_removed = False
        self.prev_phase = None
        self.was_at_target = False
        # 每个episode重置阶段奖励记录
        self.phase_reward_history = {
            "approach": False,
            "grasp": False,
            "complete": False
        }
        self.prev_dist = None

        self.grasp_entry_count = 0
        self.grasp_steps = 0
        self.grasp_tolerance_steps = 0

        # 新增：随机化初始角度，并复位
        random_offsets = np.random.uniform(-INIT_JOINT_NOISE, INIT_JOINT_NOISE, size=len(self.jointIds))
        noisy_init = np.array(INIT_MOTOR_POS) + random_offsets
        for j_id, angle in zip(self.jointIds, noisy_init):
            p.resetJointState(self.robot_body, j_id, angle)

        #重夹爪到张开位置
        open_pos = 0.3
        for gj in self.gripper_joints:
            p.resetJointState(self.robot_body,gj,open_pos)

        # 复位关节后，更新夹爪中心初始位置
        left_pos = p.getLinkState(self.robot_body, self.link_name_dict['left_finger'])[0]
        right_pos = p.getLinkState(self.robot_body, self.link_name_dict['right_finger'])[0]
        self.init_ee_pos = np.array([(left_pos[i] + right_pos[i]) / 2 for i in range(3)])

        # 移除原有的障碍物和货物
        for obstacle_id in self.obstacles_ids:
            p.removeBody(obstacle_id)
        for goods_id in self.goods_ids:
            p.removeBody(goods_id)
        self.obstacles_ids = []
        self.goods_ids = []

        # 创建多个货架，形成工业通道布局
        rows = 2
        cols = 2
        spacing_x = 1.08
        spacing_y = 1.6
        base_z = 0.0

        for i in range(rows):
            for j in range(cols):
                x = i * spacing_x + 0.1
                y = j * spacing_y - 1.0
                self.create_shelf([x, y, base_z])

        # 创建货架和货物后，更新碰撞检测器
        if self.collision_detector is not None:
            self.collision_detector.update_ids(
                obstacles_ids=self.obstacles_ids,
                goods_ids=self.goods_ids
            )

        # 过滤并随机选取可达范围内的目标货物
        R_max = 1.5 # 最大水平可达半径（可根据臂长调节）
        robot_pos, _ = p.getBasePositionAndOrientation(self.robot_body)

        # print(f"机械臂基座位置: {robot_pos}")
        # print(f"货物数量: {len(self.goods_ids)}")
        # for i, gid in enumerate(self.goods_ids):
        #     obj_pos, _ = p.getBasePositionAndOrientation(gid)
        #     dist = np.linalg.norm(np.array(obj_pos) - np.array(robot_pos))
        #     print(f"货物{i}位置: {obj_pos}, 距离: {dist:.3f}")

        reachable_goods = []
        for gid in self.goods_ids:
            obj_pos, _ = p.getBasePositionAndOrientation(gid)
            dist = np.linalg.norm(np.array(obj_pos) - np.array(robot_pos))
            if dist <= R_max:
                reachable_goods.append(gid)

        if len(reachable_goods) > 0:
            candidates = reachable_goods
        else:
            candidates = self.goods_ids
            print("警告：无可达货物，使用所有生成货物作为候选")

        if len(candidates) > 0:
            if self.is_train:
                #训练模式
                self.target_goods_id = candidates[2]
                # if self.episode_count < 2000:
                #     self.target_goods_id = candidates[2]
                # else:
                #     self.target_goods_id = np.random.choice(candidates)
            else:
                #测试模式
                print("测试模式")
                self.target_goods_id = candidates[2]
        else:
            # 无任何货物时退化到默认位置
            self.target_goods_id = candidates[0]
            print("警告：没有可用的货物，使用默认目标位置")

        target_goods_pos, _ = p.getBasePositionAndOrientation(self.target_goods_id)
        p.changeVisualShape(self.target_goods_id, -1, rgbaColor=[0.9, 0.1, 0.1, 1])

        # 直接设置目标位置
        if self.target_goods_id is not None:
            target_goods_pos, _ = p.getBasePositionAndOrientation(self.target_goods_id)
            self.target_ee_position = np.array(target_goods_pos)
            p.changeVisualShape(self.target_goods_id, -1, rgbaColor=[0.9, 0.1, 0.1, 1])
        else:
            # 缺省目标
            self.target_ee_position = np.array([0.6, 0, 1.85])

        # 设置环境状态
        self.max_episode_len = 350
        self.time_step = 0
        self.prev_action = None
        self.episode_count +=1

        return self.get_obs(),{}


    def step(self, action):
        """执行一步环境交互，根据 action 控制关节，推进仿真并返回 (obs, reward, done, info)"""
        reward = 0.0

        arm_action = action[:6] # 前六维控制夹爪
        grip_action = action[6] # 夹爪
        #机械臂关节目标位置
        target_pos = self.get_joint_position() + arm_action * (np.pi / 10)
        # 夹爪开度映射：[-1,1]->[0,0.6]rad
        # 根据动作决定控制模式
        if grip_action < 0:  # 闭合动作
            # 使用力控制，让夹爪适应物体大小
            for i in range(10):
                p.setJointMotorControlArray(
                    self.robot_body, self.jointIds, p.POSITION_CONTROL, target_pos
                )
                p.setJointMotorControl2(
                    self.robot_body, self.gripper_joints[0],
                    p.VELOCITY_CONTROL, targetVelocity=-0.1, force=30
                )
                p.setJointMotorControl2(
                    self.robot_body, self.gripper_joints[1],
                    p.VELOCITY_CONTROL, targetVelocity=-0.1, force=30
                )
                p.stepSimulation()
                if self.is_render:
                    time.sleep(0.01)
        else:  # 张开动作
            # 使用位置控制张开
            target_pos_grip = 0.3  # 张开到适当位置
            for i in range(10):
                p.setJointMotorControlArray(
                    self.robot_body, self.jointIds, p.POSITION_CONTROL, target_pos
                )
                p.setJointMotorControl2(
                    self.robot_body, self.gripper_joints[0],
                    p.POSITION_CONTROL, targetPosition=target_pos_grip, force=50
                )
                p.setJointMotorControl2(
                    self.robot_body, self.gripper_joints[1],
                    p.POSITION_CONTROL, targetPosition=target_pos_grip, force=50
                )
                p.stepSimulation()
                if self.is_render:
                    time.sleep(0.01)
                # cam_pose = self.get_camera_pose()
                # self.image = self.camera.get_image()
                # self.camera.update_camera_pose(cam_pose[0] + np.array([0., 0., 0.1]),p.getQuaternionFromEuler(p.getEulerFromQuaternion(cam_pose[1]) + np.array( [0., -np.pi / 2, 0])))

        # 计算奖励
        # 获取左右指尖位置
        left_tip_pos = np.array(p.getLinkState(self.robot_body,self.finger_tip_links[0])[0])
        right_tip_pos = np.array(p.getLinkState(self.robot_body,self.finger_tip_links[1])[0])
        # 计算指尖中心位置
        tip_pos = 0.5 * (left_tip_pos + right_tip_pos)
        # 用指尖位置计算到目标的距离
        curr_dist = np.linalg.norm(self.target_ee_position - tip_pos)
        pos_reward = np.exp(-10 * np.abs(curr_dist))  # 位置误差的指数奖励

        # 检查是否达到目标位置（使用更小的阈值）
        position_reached = curr_dist < 0.05 #距离阈值

        # 记录每步距离变动奖励，鼓励靠近目标
        if self.prev_dist is None:
            delta_dist = 0.0
        else:
            delta_dist = self.prev_dist - curr_dist
            # 防范异常爆分：单步最多±0.005m奖励
            #delta_dist = np.clip(delta_dist, -0.005, 0.005)
        self.prev_dist = curr_dist

        # 根据阶段调整权重
        if self.task_phase == "grasp":
            delta_dist_weight = 200  # grasp阶段双倍权重
            pos_reward += 2 * np.exp(-10 * curr_dist)  # 额外精确位置奖励
        else:
            delta_dist_weight = 100  # 正常权重

        # #用爪子中心姿态（更宽松）
        # if position_reached:
        #     ori_reward = np.exp(-np.abs(self.ee_pose()[1][1] - (-np.pi / 2)))  # 姿态误差的指数奖励
        # else:
        #     ori_reward = 0
        #用指尖姿态（更严格）
        left_tip_ori = np.array(p.getLinkState(self.robot_body, self.finger_tip_links[0])[1])
        right_tip_ori = np.array(p.getLinkState(self.robot_body, self.finger_tip_links[1])[1])
        # 四元数直接求和再归一化（简单平均）
        avg_quat = left_tip_ori + right_tip_ori
        avg_quat /= np.linalg.norm(avg_quat)
        # 转欧拉角
        euler_avg = p.getEulerFromQuaternion(avg_quat)
        # 计算姿态误差（这里假设关心俯仰角 pitch，即 euler[1]）
        ori_error = np.abs(euler_avg[1] - self.desired_pitch)

        # 计算抓取平面对齐度(抓取平面法向和目标物体与夹爪中心连线)
        plane_normal = self._get_gripper_plane_normal()
        to_target = (self.target_ee_position - tip_pos)
        to_target /= (np.linalg.norm(to_target) + 1e-8)
        face_align = 1.0 - abs(np.dot(plane_normal, to_target))
        w_face = 1.0

        ori_reward_raw = np.exp(-ori_error)
        face_reward_raw = w_face * face_align

        #只在真正从非 grasp 进入 grasp 时计数，并且一旦超过上限，就屏蔽 ori/face 奖励,防止一直刷分
        entering_grasp = (self.prev_phase != "grasp" and self.task_phase == "grasp")
        if entering_grasp:
            self.grasp_entry_count += 1

        over_limit = self.grasp_entry_count > MAX_GRASP_ENTRY_LIMIT

        if self.task_phase == "grasp" and not over_limit:
            #达到阈值再开始计数并衰减
            if ori_reward_raw > 0.4 or face_reward_raw > 0.4:
                # print(f"\n ori_reward_raw={ori_reward_raw},face_reward_raw={face_reward_raw}")
                self.grasp_steps += 1
                decay = np.exp(-0.05 * (self.grasp_steps-1)) #给予初期完整奖励
                ori_reward =  decay * ori_reward_raw
                face_reward = decay * face_reward_raw
                # print(f"ori_reward={ori_reward},face_reward={face_reward}")
            else:
                # 即使未达阈值，也给予小幅奖励，避免完全断崖
                ori_reward = 0.1 * ori_reward_raw
                face_reward = 0.1 * face_reward_raw
        else:
            ori_reward = 0.0
            face_reward = 0.0

        # 碰撞检测模块
        has_collision, collision_details = self.collision_detector.comprehensive_collision_detection(
            target_goods_id=self.target_goods_id,
            exclude_target_goods=True,
            verbose=False  # 设置为True可查看详细碰撞信息
        )

        # 根据碰撞类型设置不同的惩罚
        collision_penalty = 0
        if has_collision:
            if collision_details['self_collision']:
                collision_penalty = -1 # 自碰撞，最严重惩罚
            elif collision_details['agv_collision']:
                collision_penalty = -0.8 #与AGV碰撞
            elif collision_details['gripper_collision']:
                collision_penalty = -0.6 #夹爪碰撞
            elif collision_details['shelf_collision'] or collision_details['layer_collision']:
                collision_penalty = -0.4  # 与货架碰撞
            elif collision_details['ground_collision']:
                collision_penalty = -0.3  # 与地面碰撞，严重惩罚
            elif collision_details['goods_collision']:
                collision_penalty = -0.2  # 与其他货物碰撞，中等惩罚
            else:
                collision_penalty = -0.1  # 其他碰撞，一般惩罚


        # 退步惩罚
        retreat_penalty = 0.0
        if hasattr(self, 'was_at_target') and self.was_at_target and not position_reached:
            retreat_penalty = -0.5
            print("警告：离开目标位置，扣分！")
        # 更新记录
        self.was_at_target = position_reached

        # 任务状态机
        # 从start到approach（只在真正到达阈值时触发）
        if self.task_phase == "start" and position_reached:
            self.position_reached_steps +=1
            self.task_phase = "approach"
            print("开始approach阶段")

        # approach阶段：保持在目标附近累计 stay_steps
        elif self.task_phase == "approach":
            # 阶段1：接近目标位置
            if position_reached:
                self.position_reached_steps += 1
                if self.position_reached_steps >= self.required_stay_steps:
                    self.task_phase = "grasp"
                    print("开始grasp阶段")
            else:
                self.position_reached_steps = 0  # 如果离开位置，重置计数
                self.task_phase = "start"


        elif self.task_phase == "grasp":
            # 阶段2：执行抓取
            if not position_reached:
                # 离开目标点，退回到 start 阶段
                if not hasattr(self,'grasp_tolerance_steps'):
                    self.grasp_tolerance_steps = 0
                self.grasp_tolerance_steps += 1
                if self.grasp_tolerance_steps >= 3:
                    self.task_phase = "start"
                    self.position_reached_steps = 0
                    self.grasp_tolerance_steps = 0
                    print("位置偏离，从grasp退回start阶段")
            else:
                # 重新回到位置，重置容忍计数
                self.grasp_tolerance_steps = 0
                # 检查夹爪是否闭合（通过动作判断）
                grip_action = action[6]
                if grip_action < -0.5 and not self.grasp_executed:  # 夹爪闭合动作
                    # 检查夹爪是否受到阻力（说明夹到了物体）
                    left_force = p.getJointState(self.robot_body, self.gripper_joints[0])[3]  # 关节力矩
                    right_force = p.getJointState(self.robot_body, self.gripper_joints[1])[3]
                    # 如果夹爪受到足够的反作用力，说明夹到了物体
                    if abs(left_force) > 5 or abs(right_force) > 5:
                        if self.target_goods_id is not None:
                            contact_points = p.getContactPoints(self.robot_body, self.target_goods_id)
                            if len(contact_points) > 0:
                                # 成功抓取
                                self.task_phase = "complete"
                                self.grasp_executed = True
                                reward += 5
                            print("成功抓取目标物体！")

        # === 一次性阶段奖励判断 ===
        phase_reward = 0.0

        if self.task_phase != self.prev_phase:
            # 阶段上升（进入更高阶段）
            if self.task_phase in self.phase_reward_history and not self.phase_reward_history[self.task_phase]:
                if self.task_phase == "approach":
                    phase_reward = 1.0
                    print(f"[Episode {self.episode_count} | Step {self.time_step}] 进入approach阶段，加分")
                elif self.task_phase == "grasp":
                    phase_reward = 2.5
                    print(f"[Episode {self.episode_count} | Step {self.time_step}] 进入grasp阶段，加分")
                elif self.task_phase == "complete":
                    phase_reward = 6.0
                    print(f"[Episode {self.episode_count} | Step {self.time_step}] 进入complete阶段，加分")
                self.phase_reward_history[self.task_phase] = True  # 记录本阶段已奖励

        # 3. 记录当前阶段，用于下一步比较
        self.prev_phase = self.task_phase

        # 动作平滑性惩罚
        if self.prev_action is not None:
            action_change = np.linalg.norm(action - self.prev_action)
            action_smoothness_penalty = -0.1 * action_change
        else:
            action_smoothness_penalty = 0.0

        self.prev_action = action
        # print(
        #     f"Step debug: pos={1*pos_reward:.4f}, ori={2.0* ori_reward:.4f}, face={2.0 * face_reward:.4f}, penalty={collision_penalty},"
        #     f"delta_dist={delta_dist_weight * delta_dist},action={action_smoothness_penalty}, phase_r={phase_reward},retreat={retreat_penalty}")
        reward = (
                1.0 * pos_reward +  # 距离目标的指数奖励
                1.0 * ori_reward +  # 姿态奖励（pitch误差）
                1.0 * face_reward +  # 法向对齐奖励
                delta_dist_weight * delta_dist +  # 距离缩短奖励（每步递进）
                phase_reward +  # 阶段奖励（下方已归一）
                collision_penalty +  # 轻度碰撞罚
                action_smoothness_penalty +   # 平滑性惩罚
                retreat_penalty  # 任务退步惩罚
        )

        self.time_step += 1

        # 终止条件
        terminated = has_collision or (self.task_phase == "complete")
        truncated = self.time_step >= self.max_episode_len - 2

        info={
            'ori_reward': ori_reward,
            'face_reward': face_reward,
        }

        return self.get_obs(), reward, terminated, truncated, info

    def create_shelf(self, base_pos):
        """创建货架结构作为障碍物"""
        # 货架参数
        shelf_height = 1.65  # 总高度
        shelf_width = 1.2  # 宽度
        shelf_depth = 0.5  # 深度
        shelf_levels = 3  # 层数
        layer_thickness = 0.05  # 层板厚度
        post_radius = 0.025  # 柱子半径

        # 创建四根立柱
        post_height = shelf_height
        offsets = [
            [-shelf_width / 2, -shelf_depth / 2],
            [-shelf_width / 2, shelf_depth / 2],
            [shelf_width / 2, -shelf_depth / 2],
            [shelf_width / 2, shelf_depth / 2],
        ]

        post_visual = p.createVisualShape(p.GEOM_CYLINDER, radius=post_radius, length=post_height,
                                          rgbaColor=[0.3, 0.3, 0.3, 1])

        for offset in offsets:
            post_pos = [
                base_pos[0] + offset[0],
                base_pos[1] + offset[1],
                base_pos[2] + post_height / 2,
            ]
            post_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=post_radius, height=post_height)
            obstacle_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=post_id,
                baseVisualShapeIndex=post_visual,
                basePosition=post_pos,
                baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            )
            self.obstacles_ids.append(obstacle_id)

        # 创建层板
        for level in range(shelf_levels):
            z = base_pos[2] + (level + 0.5) * (shelf_height / shelf_levels)
            board_id = p.createCollisionShape(p.GEOM_BOX,
                                              halfExtents=[shelf_width / 2, shelf_depth / 2, layer_thickness / 2])
            board_visual = p.createVisualShape(p.GEOM_BOX,
                                               halfExtents=[shelf_width / 2, shelf_depth / 2, layer_thickness / 2],
                                               rgbaColor=[0.8, 0.6, 0.2, 1])
            board_pos = [base_pos[0], base_pos[1], z]
            obstacle_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=board_id,
                baseVisualShapeIndex=board_visual,
                basePosition=board_pos,
                baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            )
            self.obstacles_ids.append(obstacle_id)
            if level == 1:
                # 添加货物：一层放两个 box
                goods_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025])
                goods_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025],
                                                   rgbaColor=[0.2, 0.6, 0.9, 1])

                for i in range(2):  # 每层放两个货物
                    offset_x = (i - 0.3) * 0.5  # 分布在层板中心两边
                    goods_pos = [base_pos[0] + offset_x, base_pos[1] - 0.15, z + 0.2]
                    goods_id = p.createMultiBody(
                        baseMass=0.2,
                        baseCollisionShapeIndex=goods_shape,
                        baseVisualShapeIndex=goods_visual,
                        basePosition=goods_pos
                    )
                    self.goods_ids.append(goods_id)  # 记录货物ID


    def render(self, mode="human"):
        pass

    def _build_sim(self):
        """初始化 PyBullet 环境，加载机械臂、地面等"""
        names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

        # 基础设置
        p.resetSimulation()
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(0.01)
        # 设置AGV的初始朝向
        initial_orientation = p.getQuaternionFromEuler([0, 0, np.pi / 2])  # 旋转90度
        # 加载机械臂模型
        self.robot_body = p.loadURDF(URDF_FILENAME, DEFAULT_POSITION, baseOrientation=initial_orientation, useFixedBase=True,flags=p.URDF_USE_SELF_COLLISION)

        # 获取关节信息
        self.jointIds = []
        self.gripper_joints = []
        self.link_name_dict = {}
        self.finger_tip_links = [] #用于指尖位置
        for j in range(p.getNumJoints(self.robot_body)):
            p.changeDynamics(self.robot_body, j, linearDamping=0, angularDamping=0)
            info = p.getJointInfo(self.robot_body, j)
            jointType = info[2]
            link_name = info[-5].decode()

            self.link_name_dict[link_name] = j
            name = p.getJointInfo(self.robot_body, j)[1].decode()
            #识别机械臂关节
            if name in names:
                self.jointIds.append(j)
            #识别夹爪
            if name in ["left_finger_joint", "right_finger_joint"]:
                self.gripper_joints.append(j)
            if link_name in ["left_finger","right_finger"]:
                self.finger_tip_links.append(j)

        # 初始化关节状态
        for i in range(len(self.jointIds)):
            p.resetJointState(self.robot_body, self.jointIds[i], INIT_MOTOR_POS[i])
        #初始化夹爪到张开位置
        for grip_jiont in self.gripper_joints:
            p.resetJointState(self.robot_body,grip_jiont,0.3)

        # 设置相机视角
        p.resetDebugVisualizerCamera(
            cameraDistance=2.5,
            cameraYaw=-40,
            cameraPitch=-50,
            cameraTargetPosition=[0, 0, 1.0],
        )
        #初始化碰撞检测器
        self.collision_detector = CollisionDetector(
            robot_body = self.robot_body,
            obstacles_ids = self.obstacles_ids,
            goods_ids = self.goods_ids,
            link_name_dict = self.link_name_dict
        )


    def is_success(self, pos_threshold=0.01):
        ee_pos = self.ee_pose()[0] # 夹爪中心位置
        tar_pos = np.copy(self.target_ee_position)
        curr_dist = np.linalg.norm(tar_pos - ee_pos)
        return curr_dist < pos_threshold

    def get_joint_position(self):
        return np.array([info[0] for info in p.getJointStates(self.robot_body, self.jointIds)])

    def get_joint_velocity(self):
        return np.array([info[1] for info in p.getJointStates(self.robot_body, self.jointIds)])

    def ee_pose(self):
        # 使用夹爪中心位置
        left_pos = p.getLinkState(self.robot_body, self.link_name_dict['left_finger'])[0]
        right_pos = p.getLinkState(self.robot_body, self.link_name_dict['right_finger'])[0]
        ee_pos = np.array([(left_pos[i] + right_pos[i]) / 2 for i in range(3)])

        # 姿态仍使用末端转轴
        ee_state = p.getLinkState(self.robot_body, self.link_name_dict["link6_j6"])
        ee_ori = np.array(p.getEulerFromQuaternion(ee_state[1]))

        return ee_pos, ee_ori

    def debug_link_indices(self):
        print("=== 连杆索引调试信息 ===")

        # 获取机器人信息
        robot_info = p.getBodyInfo(self.robot_body)
        print(f"机器人名称: {robot_info[0].decode()}")

        # ✅ 检查根连杆（AGV基座）
        try:
            # 方法1：尝试获取基座状态
            base_pos, base_ori = p.getBasePositionAndOrientation(self.robot_body)
            print(f"AGV基座位置: {base_pos}")
            print("✅ AGV基座存在（根连杆）")
        except:
            print("❌ 无法访问AGV基座")

        # ✅ 检查索引-1（可能的基座链接）
        try:
            base_info = p.getLinkState(self.robot_body, -1)
            print(f"索引 -1: 位置 = {base_info[0]}")
        except Exception as e:
            print(f"索引 -1: 无法访问 ({e})")

        # 遍历所有子连杆
        print(f"\n总关节数: {p.getNumJoints(self.robot_body)}")
        for i in range(p.getNumJoints(self.robot_body)):
            joint_info = p.getJointInfo(self.robot_body, i)
            link_name = joint_info[-5].decode()  # 连杆名称
            joint_name = joint_info[1].decode()  # 关节名称
            joint_type = joint_info[2]  # 关节类型

            type_names = {0: "REVOLUTE", 1: "PRISMATIC", 4: "FIXED"}
            type_str = type_names.get(joint_type, f"TYPE_{joint_type}")

            print(f"索引 {i}: 连杆={link_name}, 关节={joint_name}, 类型={type_str}")

        # ✅ 特别检查AGV相关的连杆
        print("\n=== AGV基座验证 ===")
        if 'agv_base_link' in self.link_name_dict:
            agv_index = self.link_name_dict['agv_base_link']
            print(f"AGV基座在link_name_dict中，索引: {agv_index}")
        else:
            print("AGV基座不在link_name_dict中（正常，因为它是根连杆）")


if __name__ == "__main__":
    # 测试环境
    env = ArmScanGym(
        is_render = True,
        is_train = True
    )
    env.reset()

    for _ in range(10000):
        act = env.action_space.sample()
        obs, reward, terminated, truncated , _ = env.step(act)
        if  terminated or truncated:
            obs, _ = env.reset()