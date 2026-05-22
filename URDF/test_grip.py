import pybullet as p
import pybullet_data
import time
import math
import os

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# AGV + 机械臂 URDF
urdf_path = os.path.join(os.getcwd(), "AGV_dobot_cr5.urdf")
robot = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=False)  # 注意 useFixedBase=False

num_joints = p.getNumJoints(robot)
print("Robot has", num_joints, "joints.")
for i in range(num_joints):
    print("Joint", i, p.getJointInfo(robot, i)[1].decode('utf-8'))

p.resetDebugVisualizerCamera(
    cameraDistance=1.5,           # 相机离目标物体的距离
    cameraYaw=160,                 # 绕 Z 轴旋转角度（侧面看是 90，俯视 0）
    cameraPitch=-20,             # 上下俯仰角（-90 俯视, 0 水平）
    cameraTargetPosition=[0.3, 0.5, 0.6] # 相机对准目标点（如机械臂 base）
)

# Joint 名称索引
joint_name_to_id = {p.getJointInfo(robot, i)[1].decode('utf-8'): i for i in range(num_joints)}

t = 0
while True:
    t += 0.01
    # 定义Pos的位置
    pos = 0.1 + 1.0 * math.sin(t)
    p.stepSimulation()
    time.sleep(0.01)

    # === 机械臂控制 ===
    joint1_angle = 1.0 * math.sin(t)
    p.setJointMotorControl2(robot, joint_name_to_id["joint1"], p.POSITION_CONTROL, targetPosition=joint1_angle)

    p.setJointMotorControl2(robot, joint_name_to_id["joint2"], p.POSITION_CONTROL, targetPosition=0.3)

    gripper_angle = math.sin(3 * t)
    p.setJointMotorControl2(robot, joint_name_to_id["joint6"], p.POSITION_CONTROL, targetPosition=gripper_angle)

    # === AGV 平移控制 ===
    agv_x = 1.0 * math.sin(0.5 * t)  # ±0.5m 前后摆动
    p.resetBasePositionAndOrientation(robot, [agv_x, 0, 0], [0, 0, 0, 1])

    # === 夹爪开合 ===
    p.setJointMotorControl2(robot, joint_name_to_id["left_finger_joint"], p.POSITION_CONTROL, targetPosition=pos)
    p.setJointMotorControl2(robot, joint_name_to_id["right_finger_joint"], p.POSITION_CONTROL, targetPosition=pos)
