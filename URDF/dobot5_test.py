import pybullet as p
import pybullet_data
import time
import math

# 1. 启动 PyBullet 仿真（增加物理引擎参数）
p.connect(p.GUI)  # 如果只要后台运行用 p.DIRECT
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.resetSimulation()
p.setGravity(0, 0, -9.8)

# 设置更精确的物理参数（关键改进）
p.setPhysicsEngineParameter(
    numSolverIterations=100,  # 增加求解器迭代次数
    contactBreakingThreshold=0.0001,  # 更敏感的碰撞检测
    fixedTimeStep=1 / 1000,  # 更小的步长（1000Hz）
    restitutionVelocityThreshold=0.01  # 减少弹跳
)

# 2. 加载地面和平面
plane_id = p.loadURDF("plane.urdf")

# 3. 加载 DOBOT CR5 URDF（启用自碰撞检测）
robot_id = p.loadURDF("/DOBOT_CR5/URDF/AGV_dobot_cr5.urdf",
                      basePosition=[0, 0, 0],
                      baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
                      useFixedBase=True,
                      flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS)  # 关键改进

# 4. 获取关节信息并启用自碰撞（添加这部分）
num_joints = p.getNumJoints(robot_id)
print(f"机械臂关节数量: {num_joints}")

# 为所有连杆启用自碰撞
for i in range(num_joints):
    joint_info = p.getJointInfo(robot_id, i)
    print(f"关节 {i}: 名称={joint_info[1].decode()}, 类型={joint_info[2]}")
    p.setCollisionFilterPair(robot_id, robot_id, i, -1, 1)  # 启用与基座的碰撞

# 5. 优化关节控制（添加速度限制和位置增益）
t = 0
max_velocity = 2.0  # 限制最大速度防止突变
position_gain = 0.8  # 位置控制增益

# === 新增：依次控制每个关节转动调试 ===
joint_indices = [i for i in range(num_joints) if p.getJointInfo(robot_id, i)[2] in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]]
total_joints = len(joint_indices)
print(f"将依次测试可动关节: {joint_indices}")

# 当前要运动的关节索引
current_test_joint = 0
joint_move_started = False
joint_move_finished = False
target_position = 0.0
settle_time = 0  # 稳定时间，等待完成
settling_duration = 1.0  # 停留1秒再切换到下一个


# 设置相机视角（推荐）
p.resetDebugVisualizerCamera(
    cameraDistance=1.2,
    cameraYaw=60,
    cameraPitch=-30,
    cameraTargetPosition=[0, 0, 0.6]
)

# === 录像准备：先检查 ffmpeg 是否可用 ===
log_id = None  # ✅ 关键：初始化为 None
video_filename = "/SRTP/DOBOT_CR5/URDF/dobot_test.mp4"

try:
    # 尝试启动录像（需要系统安装 ffmpeg）
    log_id = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, video_filename)
    print(f"🎥 开始录制视频: {video_filename}")
except Exception as e:
    print(f"⚠️ 录像启动失败（可能缺少 ffmpeg）: {e}")
    log_id = None  # 确保不会误操作

done_printed = False
try:
    while True:
        # 获取当前时间（用于仿真步进）
        p.stepSimulation()
        time.sleep(1.0 / 1000.0)

        if current_test_joint < total_joints:
            joint_idx = joint_indices[current_test_joint]

            if not joint_move_started:
                # 设置目标位置（正负交替，避免极限位置）
                angle_per_joint = math.pi / 4
                target_position = angle_per_joint if current_test_joint % 2 == 0 else -angle_per_joint
                print(f"→ 开始测试关节 {joint_idx} (编号 {current_test_joint + 1}/{total_joints}), 目标角度: {math.degrees(target_position):.1f}°")

                joint_move_started = True
                joint_move_finished = False

            # 获取当前关节位置
            joint_state = p.getJointState(robot_id, joint_idx)
            current_pos = joint_state[0]

            # 判断是否到达目标（允许一定误差）
            if abs(current_pos - target_position) < 0.01:
                if not joint_move_finished:
                    joint_move_finished = True
                    print(f"✔ 关节 {joint_idx} 到位！等待 {settling_duration} 秒...")
            else:
                if not joint_move_finished:
                    # 控制该关节运动
                    p.setJointMotorControl2(
                        bodyUniqueId=robot_id,
                        jointIndex=joint_idx,
                        controlMode=p.POSITION_CONTROL,
                        targetPosition=target_position,
                        force=50,
                        positionGain=position_gain,
                        velocityGain=1.0,
                        maxVelocity=max_velocity
                    )

            # 如果已到位，开始计时稳定时间
            if joint_move_finished:
                settle_time += 0.001  # 因为 step 是 1ms
                if settle_time >= settling_duration:
                    # 重置状态，准备下一个
                    current_test_joint += 1
                    joint_move_started = False
                    joint_move_finished = False
                    settle_time = 0
                    print("-" * 50)
        else:
            if not done_printed:  # 只打印一次
                print("✅ 所有关节测试完成！持续仿真中...（按 Ctrl+C 退出）")
                done_printed = True
            # 可选：所有测试完后保持最后姿态
            pass

except KeyboardInterrupt:
    print("\n🛑 用户中断，断开连接。")
finally:
    # ✅ 安全释放资源：顺序很重要！
    if log_id is not None:
        try:
            p.stopStateLogging(log_id)
            print(f"📹 视频已保存至: {video_filename}")
        except Exception as e:
            print(f"⚠️ 停止录像失败: {e}")

    try:
        p.disconnect()
        print("👋 物理引擎已断开。")
    except Exception as e:
        print(f"⚠️ 断开连接失败: {e}")