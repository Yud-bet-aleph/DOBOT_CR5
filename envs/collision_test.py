import numpy as np
import pybullet as p
import time
from env import ArmScanGym


def debug_collision_geometry(env):
    """检查连杆的碰撞几何体"""
    print("\n=== 碰撞几何体调试 ===")

    for name, link_idx in env.collision_detector.link_name_dict.items():
        if link_idx >= 0:  # 跳过根连杆
            try:
                # 获取连杆的AABB（轴对齐边界框）
                aabb_min, aabb_max = p.getAABB(env.robot_body, link_idx)

                # 计算边界框大小
                size = np.array(aabb_max) - np.array(aabb_min)
                volume = np.prod(size)

                print(f"连杆 {name} (索引{link_idx}):")
                print(f"  AABB: {aabb_min} -> {aabb_max}")
                print(f"  尺寸: {size}")
                print(f"  体积: {volume:.6f}")

                if volume < 1e-6:
                    print("  ⚠️ 警告：碰撞体积过小，可能无法正确检测碰撞")

            except Exception as e:
                print(f"连杆 {name}: 无法获取AABB - {e}")

def debug_collision_detection(env):
    """详细调试碰撞检测"""
    print("\n=== 详细碰撞调试 ===")

    # 手动检查PyBullet原始接触点
    self_contacts = p.getContactPoints(env.robot_body, env.robot_body)
    print(f"PyBullet自碰撞接触点总数: {len(self_contacts)}")

    if len(self_contacts) > 0:
        print("详细接触点信息:")
        for i, contact in enumerate(self_contacts):
            link_a, link_b = contact[3], contact[4]
            distance = contact[8]
            force = contact[9]

            name_a = env.collision_detector._get_link_name(link_a)
            name_b = env.collision_detector._get_link_name(link_b)

            print(f"  接触{i}: {name_a}({link_a}) ↔ {name_b}({link_b})")
            print(f"    距离: {distance:.6f}, 力: {force:.6f}")

            # 检查是否在允许列表中
            pair = (min(link_a, link_b), max(link_a, link_b))
            allowed_contacts = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (7, 9)}

            if pair in allowed_contacts:
                print(f"    状态: 允许的连接，距离阈值检查: {distance < -0.002}")
            else:
                print(f"    状态: ⚠️ 不在允许列表中，应该被检测!")

    # 调用碰撞检测器
    has_collision, details = env.collision_detector.comprehensive_collision_detection(
        target_goods_id=env.target_goods_id,
        exclude_target_goods=True,
        verbose=True
    )

    print(f"碰撞检测器结果: {has_collision}")
    print(f"自碰撞标志: {details['self_collision']}")
    print("\n=== 碰撞形状数据检查 ===")
    for i in range(p.getNumJoints(env.robot_body)):
        try:
            collision_info = p.getCollisionShapeData(env.robot_body, i)
            print(f"连杆{i}: {collision_info}")
        except:
            print(f"连杆{i}: 无碰撞数据")

    # 检查根连杆（基座）的碰撞形状
    try:
        base_collision = p.getCollisionShapeData(env.robot_body, -1)
        print(f"基座(-1): {base_collision}")
    except:
        print(f"基座(-1): 无碰撞数据")

def test_collision_detection_system(env):
    """全面测试碰撞检测系统的各项功能"""
    print("=== 碰撞检测功能测试 ===")

    # 创建环境
    env.reset()

    print(f"机器人ID: {env.robot_body}")
    print(f"碰撞检测器已初始化: {env.collision_detector is not None}")

    # 测试1: 正常状态（无碰撞）
    print("\n--- 测试1: 初始状态碰撞检测 ---")
    has_collision, details = env.collision_detector.comprehensive_collision_detection(
        target_goods_id=env.target_goods_id,
        exclude_target_goods=True,
        verbose=True
    )
    print(f"初始状态碰撞: {has_collision}")
    print("观察初始状态，按回车继续...")
    input()  # ✅ 等待用户按键

    # 测试2: 强制自碰撞
    print("\n--- 测试2: 强制自碰撞测试 ---")
    # 保存原始位置
    original_positions = env.get_joint_position()

    # 设置极端角度导致自碰撞
    dangerous_angles = [0, 0, 3.1, 2.0, 2.0, -1]
    for i, angle in enumerate(dangerous_angles):
        p.resetJointState(env.robot_body, env.jointIds[i], angle)

    # 物理步进
    for _ in range(50):
        p.stepSimulation()
        time.sleep(0.05)


    has_collision, details = env.collision_detector.comprehensive_collision_detection(
        target_goods_id=env.target_goods_id,
        exclude_target_goods=True,
        verbose=True
    )
    # 添加详细调试
    debug_collision_geometry(env)
    debug_collision_detection(env)  # ✅ 添加这行
    print(f"强制自碰撞检测: {has_collision}")
    if details['self_collision']:
        print("✅ 自碰撞检测正常工作")
    else:
        print("❌ 自碰撞检测可能有问题")
    print("观察初始状态，按回车继续...")
    input()  # ✅ 等待用户按键

    # 恢复原始位置
    for i, pos in enumerate(original_positions):
        p.resetJointState(env.robot_body, env.jointIds[i], pos)

    for _ in range(30):
        p.stepSimulation()
        time.sleep(0.03)

    # 测试3: AGV碰撞
    print("\n--- 测试3: AGV碰撞测试 ---")
    # 设置可能与AGV碰撞的角度
    agv_collision_angles = [0, -2.0, 3.1, 2.0, 2.0, -1]
    for i, angle in enumerate(agv_collision_angles):
        p.resetJointState(env.robot_body, env.jointIds[i], angle)

    for _ in range(50):
        p.stepSimulation()
        time.sleep(0.03)

    has_collision, details = env.collision_detector.comprehensive_collision_detection(
        target_goods_id=env.target_goods_id,
        exclude_target_goods=True,
        verbose=True
    )
    print(f"AGV碰撞检测: {has_collision}")
    if details['agv_collision']:
        print("✅ AGV碰撞检测正常工作")

    print("观察初始状态，按回车继续...")
    input()  # ✅ 等待用户按键
    # 恢复位置
    for i, pos in enumerate(original_positions):
        p.resetJointState(env.robot_body, env.jointIds[i], pos)

    for _ in range(30):  # ✅ 增加恢复时间
        p.stepSimulation()
        time.sleep(0.03)

    # 测试4: 地面碰撞
    print("\n--- 测试4: 地面碰撞测试 ---")
    ground_collision_angles = [1.5, 1.0, 2.0, 1.5, 0, 0]
    for i, angle in enumerate(ground_collision_angles):
        p.resetJointState(env.robot_body, env.jointIds[i], angle)

    for _ in range(50):
        p.stepSimulation()
        time.sleep(0.03)

    has_collision, details = env.collision_detector.comprehensive_collision_detection(
        target_goods_id=env.target_goods_id,
        exclude_target_goods=True,
        verbose=True
    )
    print(f"地面碰撞检测: {has_collision}")
    if details['ground_collision']:
        print("✅ 地面碰撞检测正常工作")
    print("观察初始状态，按回车继续...")
    input()  # ✅ 等待用户按键
    # 恢复位置
    for i, pos in enumerate(original_positions):
        p.resetJointState(env.robot_body, env.jointIds[i], pos)

    for _ in range(50):
        p.stepSimulation()
        time.sleep(0.03)

    # 测试5: 货架碰撞
    print("\n--- 测试5: 货架碰撞测试 ---")
    shelf_collision_angles = [1.5, 1.2, 0.5, 0, 0, 0]
    for i, angle in enumerate(shelf_collision_angles):
        p.resetJointState(env.robot_body, env.jointIds[i], angle)

    for _ in range(50):
        p.stepSimulation()
        time.sleep(0.03)

    has_collision, details = env.collision_detector.comprehensive_collision_detection(
        target_goods_id=env.target_goods_id,
        exclude_target_goods=True,
        verbose=True
    )
    print(f"货架碰撞检测: {has_collision}")
    if details['shelf_collision'] or details['layer_collision']:
        print("✅ 货架碰撞检测正常工作")
    print("观察初始状态，按回车继续...")
    input()  # ✅ 等待用户按键

    # 测试6: 夹爪碰撞
    print("\n--- 测试6: 夹爪碰撞测试 ---")
    # 设置可能导致夹爪与手臂碰撞的姿态
    gripper_collision_angles = [0, 0.5, 1.5, -1.2, 0, 0]
    for i, angle in enumerate(gripper_collision_angles):
        p.resetJointState(env.robot_body, env.jointIds[i], angle)

    for _ in range(50):
        p.stepSimulation()
        time.sleep(0.03)

    has_collision, details = env.collision_detector.comprehensive_collision_detection(
        target_goods_id=env.target_goods_id,
        exclude_target_goods=True,
        verbose=True
    )
    print(f"夹爪碰撞检测: {has_collision}")
    if details['gripper_collision']:
        print("✅ 夹爪碰撞检测正常工作")
    print("观察初始状态，按回车继续...")
    input()  # ✅ 等待用户按键
    return env


def test_step_based_collision(env):
    """测试在step函数中的碰撞检测"""
    print("\n=== Step函数碰撞检测测试 ===")


    env.reset()

    # 测试一系列可能导致碰撞的动作
    test_actions = [
        np.array([2.0, 1.5, -1.0, 0.5, 0, 0, 0]),  # 大幅度移动
        np.array([-1.5, -1.0, 0.8, -0.5, 0, 0, 0]),  # 可能自碰撞
        np.array([1.0, 2.0, 1.5, 1.0, 0, 0, 0]),  # 极端动作
    ]

    for i, action in enumerate(test_actions):
        print(f"\n测试动作 {i + 1}: {action[:6]}")

        obs, reward, terminated, truncated, _ = env.step(action)

        print(f"  奖励: {reward:.3f}")
        print(f"  终止: {terminated}")
        print(f"  截断: {truncated}")

        if terminated:
            print("  ✅ 检测到碰撞，环境正确终止")
            env.reset()  # 重置环境继续测试

        time.sleep(1)  # 观察间隔

    return env


def test_contact_points_verification(env):
    """验证PyBullet接触点与碰撞检测一致性"""
    print("\n=== 接触点验证测试 ===")

    env.reset()

    # 强制一个明显的碰撞情况
    collision_angles = [2.5, 2.0, -2.0, 1.5, 0, 0]
    for i, angle in enumerate(collision_angles):
        p.resetJointState(env.robot_body, env.jointIds[i], angle)

    for _ in range(50):
        p.stepSimulation()
        time.sleep(0.03)

    # 手动检查PyBullet接触点
    print("PyBullet原始接触点:")
    self_contacts = p.getContactPoints(env.robot_body, env.robot_body)
    ground_contacts = p.getContactPoints(env.robot_body, 0)

    print(f"  自碰撞接触点: {len(self_contacts)}")
    print(f"  地面接触点: {len(ground_contacts)}")

    # 检查与障碍物的接触
    obstacle_contacts = 0
    for obs_id in env.obstacles_ids:
        contacts = p.getContactPoints(env.robot_body, obs_id)
        obstacle_contacts += len(contacts)
    print(f"  障碍物接触点: {obstacle_contacts}")

    # 使用碰撞检测器检查
    has_collision, details = env.collision_detector.comprehensive_collision_detection(
        target_goods_id=env.target_goods_id,
        exclude_target_goods=True,
        verbose=True
    )

    print(f"\n碰撞检测器结果: {has_collision}")
    total_pybullet_contacts = len(self_contacts) + len(ground_contacts) + obstacle_contacts

    if total_pybullet_contacts > 0 and has_collision:
        print("✅ 碰撞检测与PyBullet接触点一致")
    elif total_pybullet_contacts == 0 and not has_collision:
        print("✅ 无碰撞状态一致")
    else:
        print("❌ 碰撞检测与PyBullet接触点不一致")
        print(f"   PyBullet接触点: {total_pybullet_contacts}")
        print(f"   检测器结果: {has_collision}")

    return env


def main():
    print("开始碰撞检测功能测试...\n")

    try:
        # 1. 创建一个环境，供所有测试使用
        env = ArmScanGym(is_render=True, is_train=False)

        # 2. 依次运行各个测试，传入同一个环境
        test_collision_detection_system(env)  # 修改：传入env参数
        test_step_based_collision(env)  # 修改：传入env参数
        test_contact_points_verification(env)  # 修改：传入env参数

        print("\n🎉 所有碰撞检测测试完成！")
        input("按回车键退出...")

    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        p.disconnect()

if __name__ == "__main__":
    main()
    import os

    mesh_path = "F:/PythonFiles/pythonProject/SRTP/DOBOT_CR5/URDF/meshes/"
    files = ["base.stl", "link1.stl", "link2.stl", "link3.stl", "link4.stl", "link5.stl", "link6.stl"]

    for file in files:
        full_path = os.path.join(mesh_path, file)
        print(f"{file}: {'存在' if os.path.exists(full_path) else '❌ 缺失'}")