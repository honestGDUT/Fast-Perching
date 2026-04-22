#!/usr/bin/env python3
import rospy
import math
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point, Quaternion, Twist
from tf.transformations import euler_from_quaternion
from tf.transformations import quaternion_from_euler
class MoveCurveUGV:
    def __init__(self):

        rospy.init_node('move_ugv_curve')
        
        from std_msgs.msg import Empty
        
        self.cmd_pub = rospy.Publisher('/ugv_0/cmd_vel', Twist, queue_size=10)
        self.odom_sub = rospy.Subscriber('/ugv_0/odom', Odometry, self.odom_cb)
        self.has_odom = False
        self.last_odom_msg = None
        
        # 接收外部停止指令
        rospy.Subscriber('~stop', Empty, self.stop_cb)
        self.force_stop = False
        
        # 接收外部启动指令
        rospy.Subscriber('~start', Empty, self.start_cb)
        self.started = False
        
        # 轨迹发布器 (用于在 RViz 中画线)
        self.path_pub = rospy.Publisher('/ugv_0/planning/target_path', Path, queue_size=10)
        self.path_msg = Path()
        self.path_msg.header.frame_id = "world"

        # 预设参考轨迹发布器 (用于让RViz显示出我们期望小车走的那条数学曲线)
        self.ref_path_pub = rospy.Publisher('/ugv_0/planning/ref_path', Path, queue_size=1, latch=True)
        self.ref_path_msg = Path()
        self.ref_path_msg.header.frame_id = "world"
        
        # 订阅 RViz 的 2D Nav Goal 作为目标点 (映射到 target 命名空间内)
        rospy.Subscriber('/move_base_simple/goal', PoseStamped, self.goal_cb)

        # 阿克曼小车物理与状态参数 (通过 launch 文件或参数服务器配置)
        self.x = rospy.get_param('~init_x', 2.0)
        self.y = rospy.get_param('~init_y', 0.0)
        self.z = rospy.get_param('~init_z', 0.8)
        self.yaw = rospy.get_param('~init_yaw', 0.0)
        self.v = rospy.get_param('~init_v', 0.0)
        self.L = rospy.get_param('~wheelbase', 0.5)  # 轴距
        self.max_speed = rospy.get_param('~max_speed', 1.5) # 最大速度
        
        # 目标点初始状态
        self.target_x = self.x
        self.target_y = self.y
        self.has_target = False

        # --- 预设曲线模式配置 ---
        # 默认设为True，小车将走预设曲线；设为False则通过RViz鼠标点击控制
        self.use_curve = rospy.get_param('~use_curve', True)
        self.curve_type = rospy.get_param('~curve_type', '8_figure') # '8_figure', 's_curve', 或 'straight_line'
        self.curve_center_x = rospy.get_param('~curve_center_x', 2.0)
        self.curve_center_y = rospy.get_param('~curve_center_y', 0.0)

        # --- G2 回旋线八字形核心参数 ---
        # g2_r_arc: 两侧圆环的稳态半径(越大约宽高，不能小于车辆物理极限转弯半径)
        self.g2_r_arc = rospy.get_param('~g2_r_arc', 2.0)
        # g2_theta_0: 中心交叉点的出弯交汇角 (单位：度，推荐 20~45度)
        self.g2_theta_0 = rospy.get_param('~g2_theta_0', 30.0)
        # g2_L_c: 回旋线(缓和曲线)的长度，即方向盘从正中打到最大的距离
        self.g2_L_c = rospy.get_param('~g2_L_c', 2.0)
        
        self.time_sec = 0.0
        # 兔子(跟踪点)的恒定物理线速度巡航
        self.rabbit_v = self.max_speed * 0.8 

        if self.use_curve:
            # 采用工业级 G2 八字形轨道生成 (内置初始化)
            self._generate_ref_curve()
            self.v = self.rabbit_v

        # --- 新增: PID 控制器状态与参数 ---
        self.kp = rospy.get_param('~kp', 1.5)
        self.ki = rospy.get_param('~ki', 0.05)
        self.kd = rospy.get_param('~kd', 0.1)
        self.err_sum = 0.0
        self.last_err = 0.0

        # 仿真时钟 50 Hz
        self.timer = rospy.Timer(rospy.Duration(0.02), self.update)
        
        # 提前生成完整的预设曲线，供RViz显示
        if self.use_curve:
            self._generate_ref_curve()

    def _generate_ref_curve(self):
        if self.curve_type == 's_curve':
            self._generate_s_curve()
        elif self.curve_type == 'straight_line':
            self._generate_straight_line()
        else:
            self._generate_8_figure_curve()

    def _generate_straight_line(self):
        # =================================================================
        # 一直往前走的纯直线
        # =================================================================
        self.ref_track = []
        self.ref_path_msg.poses = []
        
        s_step = 0.02
        total_length = 800.0  # 向前延伸 800m
        
        cur_x = self.curve_center_x
        cur_y = self.curve_center_y
        
        s = 0.0
        yaw = 0.0
        while s < total_length:
            self.ref_track.append({'x': cur_x + s, 'y': cur_y, 'yaw': yaw})
            
            # 每隔一段向 RViz 追加用于显示的点
            if len(self.ref_track) % 10 == 0:
                ps = PoseStamped()
                ps.pose.position.x = cur_x + s
                ps.pose.position.y = cur_y
                ps.pose.position.z = self.z
                q = quaternion_from_euler(0, 0, yaw)
                ps.pose.orientation = Quaternion(*q)
                self.ref_path_msg.poses.append(ps)
                
            s += s_step

        self.track_length = len(self.ref_track) * s_step
        self.s_step = s_step
        self.s_current = 0.0
        
        if self.ref_track:
            self.x = self.ref_track[0]['x']
            self.y = self.ref_track[0]['y']
            self.yaw = self.ref_track[0]['yaw']

    def _generate_s_curve(self):
        # =================================================================
        # 持续向前的平滑 S型曲线 (基于正弦波 y = A * sin(k*x))
        # =================================================================
        L = self.L
        delta_max = math.radians(35) # 假设最大打满舵角为35度
        R_min = L / math.tan(delta_max)
        
        # 为了让小车能过弯，保证最小曲率半径大于物理极限
        R_arc = max(self.g2_r_arc, 1.2 * R_min) 
        K_max = 1.0 / R_arc                     
        
        # 设定幅度与周期频率
        #正弦曲线为: y = A * sin(k*x)
        #最大二次导(约等于最大曲率)为: A * k^2 <= K_max
        A = 5.0 # S曲线宽 10m
        k = math.sqrt(K_max / A) * 0.8 # 留有20%安全余裕
        
        self.ref_track = []
        self.ref_path_msg.poses = []
        
        s_step = 0.02
        total_length = 800.0  # 向前延伸 800m
        
        cur_x = self.curve_center_x
        cur_y = self.curve_center_y
        
        x = 0.0
        s = 0.0
        while s < total_length:
            y = A * math.sin(k * x)
            dy_dx = A * k * math.cos(k * x)
            yaw = math.atan(dy_dx)
            
            self.ref_track.append({'x': cur_x + x, 'y': cur_y + y, 'yaw': yaw})
            
            # 每隔一段向 RViz 追加用于显示的点
            if len(self.ref_track) % 10 == 0:
                ps = PoseStamped()
                ps.pose.position.x = cur_x + x
                ps.pose.position.y = cur_y + y
                ps.pose.position.z = self.z
                q = quaternion_from_euler(0, 0, yaw)
                ps.pose.orientation = Quaternion(*q)
                self.ref_path_msg.poses.append(ps)
                
            # 沿着弧长 s 积分来增加 x：ds = sqrt(dx^2 + dy^2) = dx * sqrt(1 + dy_dx^2)
            dx = s_step / math.sqrt(1 + dy_dx**2)
            x += dx
            s += s_step

        self.track_length = len(self.ref_track) * s_step
        self.s_step = s_step
        self.s_current = 0.0
        
        if self.ref_track:
            self.x = self.ref_track[0]['x']
            self.y = self.ref_track[0]['y']
            self.yaw = self.ref_track[0]['yaw']

    def _generate_8_figure_curve(self):
        # =================================================================
        # 工业级方案：回旋线(Clothoid) + 定曲率圆弧(Arc) + 直线 拼接的 G2八字形
        # =================================================================
        
        # 1. 计算核心物理阈值
        L = self.L
        delta_max = math.radians(35) # 假设最大打满舵角为35度
        R_min = L / math.tan(delta_max)
        
        # 2. 从配置载入几何特征并进行物理兜底保护
        R_arc = max(self.g2_r_arc, 1.2 * R_min) # 圆弧段半径预留安全余量
        K_max = 1.0 / R_arc                     # 最大曲率
        
        theta_0 = math.radians(self.g2_theta_0) # 交叉点航向角
        L_c = max(self.g2_L_c, R_arc / 3.0)     # 回旋线长度 (保证足够平滑)
        delta_theta_c = L_c * K_max / 2.0       # 回旋线段提供的航向角变化
        
        # 半个环的转角需求: 从交叉点 theta_0 转到与X轴平行(即 -90度 apex点)
        total_turn_to_apex = math.pi / 2.0 + theta_0 
        L_a_half = (total_turn_to_apex - delta_theta_c) / K_max
        if L_a_half < 0:
            L_a_half = 0.5 # 兜底机制
            
        # 3. 积分计算弯段(Curve)自身的Y偏移，以求出必须多长的直线段才能保证准确穿过原点
        s_step = 0.02
        tc_y, tc_yaw = 0.0, theta_0
        # 模拟从交叉点发车进入回旋线
        for i in range(int(L_c/s_step)):
            kappa = -K_max * (i * s_step / L_c)
            tc_yaw += kappa * s_step
            tc_y += math.sin(tc_yaw) * s_step
        # 模拟进入前半段圆弧抵达 Apex
        for i in range(int(L_a_half/s_step)):
            kappa = -K_max
            tc_yaw += kappa * s_step
            tc_y += math.sin(tc_yaw) * s_step
            
        # 根据对称性计算交叉所需直线距离 L_s
        L_s = -tc_y / math.sin(theta_0) if math.sin(theta_0) != 0 else 0
        if L_s < 0: L_s = 0.5

        # 4. 正式组装闭环 G2 八字形
        self.ref_track = []
        self.ref_path_msg.poses = []
        cur_x, cur_y, cur_yaw = self.curve_center_x, self.curve_center_y, theta_0
        
        def add_segment(length, k_start, k_end):
            nonlocal cur_x, cur_y, cur_yaw
            steps = int(length / s_step)
            for i in range(steps):
                s = i * s_step
                kappa = k_start + (k_end - k_start) * (s / length)
                cur_yaw += kappa * s_step
                cur_yaw = (cur_yaw + math.pi) % (2*math.pi) - math.pi
                cur_x += math.cos(cur_yaw) * s_step
                cur_y += math.sin(cur_yaw) * s_step
                
                # 保存轨迹用于连续跟踪
                self.ref_track.append({'x':cur_x, 'y':cur_y, 'yaw':cur_yaw})
                
                # 降采样存入 Path 提供给 RViz 显示以避免卡顿
                if len(self.ref_track) % 4 == 0:
                    ps = PoseStamped()
                    ps.pose.position.x = cur_x
                    ps.pose.position.y = cur_y
                    ps.pose.position.z = self.z
                    q = quaternion_from_euler(0, 0, cur_yaw)
                    ps.pose.orientation = Quaternion(*q)
                    self.ref_path_msg.poses.append(ps)

        # 右半环 (第一/四象限，曲率为负，顺时针闭合)
        add_segment(L_s, 0.0, 0.0)                                # 出发直线
        add_segment(L_c, 0.0, -K_max)                             # 入弯回旋线
        add_segment(L_a_half * 2.0, -K_max, -K_max)               # 定曲率圆弧
        add_segment(L_c, -K_max, 0.0)                             # 出弯回旋线
        add_segment(L_s, 0.0, 0.0)                                # 回归起点直线
        
        # 左半环 (第三/二象限，曲率为正，逆时针闭合)
        add_segment(L_s, 0.0, 0.0)                                
        add_segment(L_c, 0.0, K_max)                              
        add_segment(L_a_half * 2.0, K_max, K_max)                 
        add_segment(L_c, K_max, 0.0)                              
        add_segment(L_s, 0.0, 0.0)                                
        
        # 【强物理约束修复】暴力消除由于离散时间微积分积累的闭环漂移(Gap)
        err_x = self.ref_track[-1]['x'] - self.ref_track[0]['x']
        err_y = self.ref_track[-1]['y'] - self.ref_track[0]['y']
        err_yaw = self.ref_track[-1]['yaw'] - self.ref_track[0]['yaw']
        
        N = len(self.ref_track)
        for i, pt in enumerate(self.ref_track):
            ratio = i / (N - 1)
            pt['x'] -= err_x * ratio
            pt['y'] -= err_y * ratio
            pt['yaw'] -= err_yaw * ratio

        self.track_length = len(self.ref_track) * s_step
        self.s_step = s_step
        self.s_current = 0.0
        
        # 获取了完美的初值，强制覆盖把车无损放到轨道发车区
        if self.ref_track:
            self.x = self.ref_track[0]['x']
            self.y = self.ref_track[0]['y']
            self.yaw = self.ref_track[0]['yaw']

    def stop_cb(self, msg):
        self.force_stop = True
        self.started = False
        rospy.logwarn("Ackermann Car Received Stop Command! Vehicle halted.")

    def start_cb(self, msg):
        self.started = True
        self.force_stop = False
        rospy.loginfo("Ackermann Car Received Start Command! Vehicle moving.")

    def goal_cb(self, msg):
        self.target_x = msg.pose.position.x
        self.target_y = msg.pose.position.y
        self.has_target = True
        self.started = True
        self.force_stop = False
        rospy.loginfo("Ackermann Car Received RViz Goal: x=%.2f, y=%.2f", self.target_x, self.target_y)


    def odom_cb(self, msg):
        self.has_odom = True
        self.last_odom_msg = msg
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        self.z = msg.pose.pose.position.z
        
        q = (msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w)
        euler = euler_from_quaternion(q)
        self.yaw = euler[2]

    def update(self, event):

        if self.force_stop:
            self.v = max(self.v - 0.2, 0.0)
            self.has_target = False
            self.use_curve = False
            self.started = False

        if not self.started:
            self.v = 0.0

        # --- 预设曲线轨迹生成 (工业级 G2 曲线跟踪) ---
        if self.use_curve and self.started:
            # --- 修复：小车起步或者受到干扰偏离航线时，必须根据小车的真实坐标寻找轨道上最近的点，而不是只凭时间或者期望速度盲跑盲算 ---
            # 为了效率，我们只在小车当前进度 (s_current) 附近一小段或全局寻找最近点来纠正 s_current
            min_dist = float('inf')
            best_s = self.s_current
            
            # 首先尝试在整个轨迹里为真实的小车找个家 (或者附近前后一段范围内)
            # 对于8字形，全局搜索也不会太慢（轨迹大概几百个点）
            # 为了防止跨越交叉点时跳跃，我们在最近的 +- 5 米的弧长范围内搜局部最优，如果没搜到就全局搜
            search_range = int(5.0 / self.s_step)
            start_idx = int(self.s_current / self.s_step)
            N = len(self.ref_track)
            
            if N > 0:
                for i in range(-search_range, search_range):
                    idx = (start_idx + i) % N
                    pt = self.ref_track[idx]
                    d_sq = (pt['x'] - self.x)**2 + (pt['y'] - self.y)**2
                    if d_sq < min_dist:
                        min_dist = d_sq
                        best_s = idx * self.s_step
                
                # 如果这个小范围没找到足够近的(比如刚发车时小车实际上离轨道的初始点很远由于各种原因)，执行全局搜索
                if min_dist > 5.0**2:
                    min_dist = float('inf')
                    for i, pt in enumerate(self.ref_track):
                        d_sq = (pt['x'] - self.x)**2 + (pt['y'] - self.y)**2
                        if d_sq < min_dist:
                            min_dist = d_sq
                            best_s = i * self.s_step
            
                self.s_current = best_s
            
            # 预瞄距离动态缩放：高曲率过弯及低速时缩短视野，防止切内弯
            lookahead_d = max(1.2, self.v * 0.8)  
            
            if self.curve_type in ['s_curve', 'straight_line']:
                # 持续向前的S曲线或直线不循环遍历，超过终点就自动截断刹车
                if self.s_current > self.track_length - lookahead_d - 1.0:
                    self.s_current = self.track_length - lookahead_d - 1.0
                    self.rabbit_v = 0.0 # 强制停止目标点运动
            else:
                # 8字形需要循环遍历
                self.s_current %= self.track_length
            
            # 由于我们的轨迹已经是高分辨率(0.02m)生成的 G2 连续表，直接查表即可得到预瞄点
            if self.curve_type in ['s_curve', 'straight_line']:
                s_target = min(self.s_current + lookahead_d, self.track_length - 0.02)
            else:
                s_target = (self.s_current + lookahead_d) % self.track_length
                
            idx = int(s_target / self.s_step) % len(self.ref_track)
            
            self.target_x = self.ref_track[idx]['x']
            self.target_y = self.ref_track[idx]['y']
            self.has_target = True

        delta = 0.0
        if self.has_target:
            dx = self.target_x - self.x
            dy = self.target_y - self.y
            dist = math.hypot(dx, dy)
            
            if dist > 0.2:
                target_yaw = math.atan2(dy, dx)
                alpha = target_yaw - self.yaw
                # 角度归一化到 [-pi, pi]
                alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
                
                # --- PID 控制算法 (替换纯跟踪) 计算前轮转向角 delta ---
                # 用 alpha(视线夹角误差) 作为 error
                error = alpha
                dt = 0.02
                
                # I: 积分项累计与积分限幅防饱和 (Anti-windup)
                self.err_sum += error * dt
                self.err_sum = max(-1.0, min(1.0, self.err_sum))
                
                # D: 微分项 (预测误差变化趋势)
                err_diff = (error - self.last_err) / dt
                self.last_err = error
                
                # PID 控制律：P修正当前偏差，I消除稳态圆弧偏差，D提供阻尼抑制震荡
                delta = self.kp * error + self.ki * self.err_sum + self.kd * err_diff
                
                # 限制机械结构最大打舵角度 (比如 45 度)
                delta = max(-math.pi/6, min(math.pi/6, delta))
                
                # 平滑加速: 车速要收敛到曲线设计的兔子合适速度，而不是盲目冲击车辆自身的绝对极速
                self.v = min(self.v + 0.05, self.rabbit_v)
            else:
                # 抵达目标点，刹车
                self.v = max(self.v - 0.1, 0.0) 
                if self.v == 0.0:
                    self.has_target = False
        else:
            self.v = max(self.v - 0.1, 0.0) 
            
        # --- 发布 Twist 控制指令 ---
        cmd = Twist()
        cmd.linear.x = self.v
        cmd.angular.z = (self.v / self.L) * math.tan(delta) if self.L > 0 else 0.0
        self.cmd_pub.publish(cmd)

        if not self.has_odom:
            return

        # --- 记录并发布轨迹 Path ---
        pose_stamped = PoseStamped()
        pose_stamped.header = self.last_odom_msg.header
        pose_stamped.pose = self.last_odom_msg.pose.pose
        self.path_msg.poses.append(pose_stamped)
        
        # 防止内存爆炸: 保留最近的 2000 个路径点 (50Hz 下大约是过去 40 秒的连续轨迹)
        if len(self.path_msg.poses) > 2000:
            self.path_msg.poses.pop(0)

        # 更新大轨道的时戳并发布
        self.path_msg.header.stamp = rospy.Time.now()
        self.path_pub.publish(self.path_msg)
        
        # 周期性发布预设参考曲线 (以1Hz频率广播给刚开的RViz接收)
        if self.use_curve and int(self.time_sec * 50) % 50 == 0:
            self.ref_path_msg.header.stamp = rospy.Time.now()
            self.ref_path_pub.publish(self.ref_path_msg)

if __name__ == '__main__':
    try:
        node = MoveCurveUGV()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
