import pybullet as p

class CollisionDetector:
    """机械臂碰撞检测类，检测所有连杆间、夹爪与连杆、连杆与AGV、连杆与地面碰撞。"""

    def __init__(self, robot_body: int, obstacles_ids: list, goods_ids: list, link_name_dict: dict):
        self.robot_body = robot_body
        self.obstacles_ids = obstacles_ids
        self.goods_ids = goods_ids
        self.link_name_dict = link_name_dict

    def comprehensive_collision_detection(self, target_goods_id=None, exclude_target_goods=True, verbose=False):
        collision_info = {
            'has_collision': False,
            'self_collision': False,
            'gripper_collision': False,
            'agv_collision': False,
            'ground_collision': False,
            'shelf_collision': False,
            'layer_collision': False,
            'goods_collision': False,
            'details': []
        }

        # 一次性获取所有需要的 contact points
        self_contacts = p.getContactPoints(self.robot_body, self.robot_body)
        ground_contacts = p.getContactPoints(self.robot_body, 0)
        obstacle_contacts = {oid: p.getContactPoints(self.robot_body, oid)
                             for oid in self.obstacles_ids if p.getContactPoints(self.robot_body, oid)}
        goods_contacts = {gid: p.getContactPoints(self.robot_body, gid)
                          for gid in self.goods_ids if p.getContactPoints(self.robot_body, gid)}

        # 1. 机械臂任意连杆间自碰撞
        self_coll = self._check_self_collision(self_contacts)
        if self_coll['detected']:
            collision_info['self_collision'] = True
            collision_info['has_collision'] = True
            collision_info['details'].extend(self_coll['details'])

        # 2. 夹爪与非末端连杆碰撞
        grip_coll = self._check_gripper_collision(self_contacts)
        if grip_coll['detected']:
            collision_info['gripper_collision'] = True
            collision_info['has_collision'] = True
            collision_info['details'].extend(grip_coll['details'])

        # 3. 机械臂连杆与AGV基座/安装座碰撞
        agv_coll = self._check_agv_collision(self_contacts)
        if agv_coll['detected']:
            collision_info['agv_collision'] = True
            collision_info['has_collision'] = True
            collision_info['details'].extend(agv_coll['details'])

        # 4. 机械臂连杆与地面碰撞
        ground_coll = self._check_ground_collision(ground_contacts)
        if ground_coll['detected']:
            collision_info['ground_collision'] = True
            collision_info['has_collision'] = True
            collision_info['details'].extend(ground_coll['details'])

        # 5. 货架立柱碰撞
        shelf_coll = self._check_shelf_posts_collision(obstacle_contacts)
        if shelf_coll['detected']:
            collision_info['shelf_collision'] = True
            collision_info['has_collision'] = True
            collision_info['details'].extend(shelf_coll['details'])

        # 6. 货架层板碰撞
        layer_coll = self._check_layer_collision(obstacle_contacts)
        if layer_coll['detected']:
            collision_info['layer_collision'] = True
            collision_info['has_collision'] = True
            collision_info['details'].extend(layer_coll['details'])

        # 7. 与非目标货物碰撞
        if exclude_target_goods and target_goods_id is not None:
            goods_coll = self._check_non_target_goods_collision(goods_contacts,target_goods_id)
            if goods_coll['detected']:
                collision_info['goods_collision'] = True
                collision_info['has_collision'] = True
                collision_info['details'].extend(goods_coll['details'])

        if verbose and collision_info['has_collision']:
            print("=== 碰撞检测结果 ===")
            for d in collision_info['details']:
                print("- " + d)

        return collision_info['has_collision'], collision_info

    def _check_self_collision(self,contacts):
        """基于URDF真实连接关系的自碰撞检测"""
        result = {'detected': False, 'details': []}

        # 根据URDF文件定义的真实父子连接关系
        allowed_contacts = {
            # 基于你的URDF，这些是正常的直接连接
            (0, 1),  # robot_base_link → link1_j1
            (1, 2),  # link1_j1 → link2_j2
            (2, 3),  # link2_j2 → link_j2_j3_connector (FIXED)
            (3, 4),  # link_j2_j3_connector → link3_j3
            (4, 5),  # link3_j3 → link4_j4
            (5, 6),  # link4_j4 → link5_j5
            (6, 7),  # link5_j5 → link6_j6
            (7, 8),  # link6_j6 → left_finger
            (7, 9),  # link6_j6 → right_finger
        }

        for contact in contacts:
            # print(f"Detected contact between link {contact[3]} and link {contact[4]}, distance: {contact[8]}")
            a, b = contact[3], contact[4] # 物体上的连杆索引
            contact_distance = contact[8] # 物体之间的穿透深度

            # 标准化连接对（小索引在前）
            contact_pair = (min(a, b), max(a, b))

            # 检查是否是允许的正常连接
            is_allowed = contact_pair in allowed_contacts
            # 即使是允许的连接，如果穿透过深也是问题
            is_severe_penetration = contact_distance < -0.002  # 2mm穿透阈值

            if not is_allowed or is_severe_penetration:
                result['detected'] = True
                name_a = self._get_link_name(a)
                name_b = self._get_link_name(b)

                if not is_allowed:
                    result['details'].append(f"异常自碰撞: {name_a} ↔ {name_b}")
                else:
                    result['details'].append(f"严重穿透: {name_a} ↔ {name_b} (深度: {-contact_distance:.3f}mm)")

        return result

    def _check_gripper_collision(self,contacts):
        """检测夹爪与任何非末端连杆，以及左右夹爪互相碰撞。"""
        result = {'detected': False, 'details': []}
        # 获取夹爪索引（安全）
        left_idx = self.link_name_dict.get('left_finger')
        right_idx = self.link_name_dict.get('right_finger')
        gripper_indices = [idx for idx in [left_idx, right_idx] if idx is not None]
        if not gripper_indices:
            return result  # 没有夹爪，无需检测
        # 获取末端连杆索引（安全）
        end_idx = self.link_name_dict.get('link6_j6')
        if end_idx is None:
            # 如果没有末端连杆定义，那么所有夹爪接触都视为异常
            normal_pairs = set()
        else:
            normal_pairs = {(min(end_idx, idx), max(end_idx, idx)) for idx in gripper_indices}

        for c in contacts:
            # print(f"Detected contact between link {c[3]} and link {c[4]}, distance: {c[8]}")
            a, b, dist = c[3], c[4], c[8]
            if dist >= -0.001:  # 无穿透或轻微接触，忽略
                continue
            if a in gripper_indices or b in gripper_indices:
                pair = (min(a, b), max(a, b))
                if pair not in normal_pairs:  # 不是正常接触
                    result['detected'] = True
                    name_a = self._get_link_name(a)
                    name_b = self._get_link_name(b)
                    if a in gripper_indices and b in gripper_indices:
                        result['details'].append("左右夹爪相互碰撞")
                    else:
                        gripper_name = name_a if a in gripper_indices else name_b
                        other_name = name_b if a in gripper_indices else name_a
                        result['details'].append(f"夹爪{gripper_name} ↔ {other_name} 异常碰撞")
        return result

    def _check_agv_collision(self,contacts):
        """检测任意连杆与AGV基座（-1）或AGV安装座（index 0）碰撞"""
        result = {'detected': False, 'details': []}
        for contact in contacts:
            # print(f"Detected contact between link {contact[3]} and link {contact[4]}, distance: {contact[8]}")
            a, b = contact[3], contact[4]
            # 检查是否涉及AGV基座(-1)或安装座(0)
            if (a == -1 and b > 0) or (b == -1 and a > 0) or \
                    (a == 0 and b > 1) or (b == 0 and a > 1):
                result['detected'] = True
                active_link = b if a in (-1, 0) else a
                name = self._get_link_name(active_link)
                if a == -1 or b == -1:
                    result['details'].append(f"{name} ↔ AGV 碰撞")
                else:
                    result['details'].append(f"{name} ↔ 机械臂安装座 碰撞")
        return result

    def _check_ground_collision(self,contacts):
        """检测任何连杆与地面ID=0的碰撞。"""
        result = {'detected': False, 'details': []}
        for c in contacts:
            idx = c[3]
            if idx > 0:
                name = self._get_link_name(idx)
                result['detected'] = True
                result['details'].append(f"{name} ↔ 地面 碰撞")
        return result

    def _check_shelf_posts_collision(self,contacts):
        """检测与货架立柱的碰撞（前16个障碍物）。"""
        result = {'detected': False, 'details': []}
        for i, oid in enumerate(self.obstacles_ids[:16]):
            if oid in contacts:
                for c in contacts[oid]:
                    name = self._get_link_name(c[3])
                    shelf = i // 4 + 1
                    result['detected'] = True
                    result['details'].append(f"{name} ↔ 货架{shelf}立柱 碰撞")
        return result

    def _check_layer_collision(self,contacts):
        """检测与货架层板的碰撞（障碍物16之后）。"""
        result = {'detected': False, 'details': []}
        for i, oid in enumerate(self.obstacles_ids[16:]):
            if oid in contacts:
                for c in contacts[oid]:
                    name = self._get_link_name(c[3])
                    shelf = i // 3 + 1
                    layer = i % 3 + 1
                    result['detected'] = True
                    result['details'].append(f"{name} ↔ 货架{shelf}第{layer}层 碰撞")
        return result

    def _check_non_target_goods_collision(self, contacts,target_id):
        """检测与非目标货物的碰撞。"""
        result = {'detected': False, 'details': []}
        for gid in self.goods_ids:
            if gid == target_id: continue
            if gid in contacts:
                for c in contacts[gid]:
                    name = self._get_link_name(c[3])
                    result['detected'] = True
                    result['details'].append(f"{name} ↔ 其他货物 碰撞")
        return result

    def _get_link_name(self, link_index):
        """根据连杆索引获取连杆名称"""
        # 特殊索引处理
        if link_index == -1:
            return "AGV基座"
        # 反向查找连杆名称
        for name, index in self.link_name_dict.items():
            if index == link_index:
                return name
        # 如果找不到对应名称，返回通用名称
        return f"连杆_{link_index}"

    def update_ids(self, obstacles_ids=None, goods_ids=None):
        """更新障碍物和货物ID列表（用于环境重置后）"""
        if obstacles_ids is not None:
            self.obstacles_ids = obstacles_ids
        if goods_ids is not None:
            self.goods_ids = goods_ids
