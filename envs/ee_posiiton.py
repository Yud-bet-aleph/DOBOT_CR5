import pybullet as p
import pybullet_data
import numpy as np

# 改成你的 URDF 路径
URDF = "F:/PythonFiles/pythonProject/SRTP/DOBOT_CR5/URDF/AGV_dobot_cr5.urdf"
INIT_MOTOR_POS = [0, -2.0, 3.1, 2.0, 2.0, -1]

# 1. 启动 PyBullet
cid = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")
# 2. 加载机械臂
base_pos =[-0.1, -0.25, 0]
robot = p.loadURDF(URDF, base_pos, useFixedBase=True)
# 3. 复位关节
joint_ids = [i for i in range(p.getNumJoints(robot)) if p.getJointInfo(robot,i)[1].decode() in
             ["joint1","joint2","joint3","joint4","joint5","joint6"]]
for j_id, angle in zip(joint_ids, INIT_MOTOR_POS):
    p.resetJointState(robot, j_id, angle)
# 4. 读取末端坐标
ee_pos, _ = p.getLinkState(robot, p.getNumJoints(robot)-1)[:2]
print("建议 INIT_EE_POS =", np.round(ee_pos, 4))
while p.isConnected(cid):
    p.stepSimulation()
p.disconnect()
