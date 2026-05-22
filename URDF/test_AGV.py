import pybullet as p
import pybullet_data
import time
import math
import os

# 初始化 PyBullet
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.resetSimulation()
p.setGravity(0, 0, -9.81)
p.loadURDF("plane.urdf")

# 加载机器人 URDF（建议 z 稍微抬高）
urdf_path = os.path.join(os.getcwd(), "AGV_with_dobotcr5.urdf")
robotId = p.loadURDF(
    urdf_path,
    basePosition=[0, 0, 0.05],  # 提高初始位姿避免穿插
    useFixedBase=False,
    flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_INERTIA_FROM_FILE
)

# 获取关节总数并筛选机械臂关节
num_joints = p.getNumJoints(robotId)
arm_joint_indices = []

print(f"Total joints: {num_joints}")
for i in range(num_joints):
    joint_info = p.getJointInfo(robotId, i)
    joint_name = joint_info[1].decode('utf-8')
    joint_type = joint_info[2]
    print(f"Joint {i}: {joint_name}, type {joint_type}")
    if joint_type == p.JOINT_REVOLUTE or joint_type == p.JOINT_PRISMATIC:
        arm_joint_indices.append(i)

# 添加用户滑块控制底盘位姿
x_slider = p.addUserDebugParameter("AGV X", -2, 2, 0.0)
y_slider = p.addUserDebugParameter("AGV Y", -2, 2, 0.0)
yaw_slider = p.addUserDebugParameter("AGV Yaw", -3.14, 3.14, 0.0)

# 控制参数
max_velocity = 2.0
position_gain = 0.8

# 计时开始
start_time = time.time()

# 主循环
while p.isConnected():
    current_time = time.time() - start_time
    t = current_time  # 非常关键：正弦时间变量

    # 读取底盘位姿控制滑块
    x = p.readUserDebugParameter(x_slider)
    y = p.readUserDebugParameter(y_slider)
    yaw = p.readUserDebugParameter(yaw_slider)
    quat = p.getQuaternionFromEuler([0, 0, yaw])
    p.resetBasePositionAndOrientation(robotId, [x, y, 0.05], quat)

    # 控制机械臂做正弦摆动
    for idx, joint_index in enumerate(arm_joint_indices):
        target_pos = 0.5 * math.sin(t + idx)  # 可调振幅和频率

        p.setJointMotorControl2(
            bodyUniqueId=robotId,
            jointIndex=joint_index,
            controlMode=p.POSITION_CONTROL,
            targetPosition=target_pos,
            targetVelocity=0,
            force=50,
            positionGain=position_gain,
            velocityGain=1.0,
            maxVelocity=max_velocity
        )

    p.stepSimulation()
    time.sleep(1. / 240.)
