import re

with open('/home/hzh/catkin_ws/src/Fast-Perching/src/planning/scripts/ackermann_sim.py', 'r') as f:
    text = f.read()

# Modify imports
text = text.replace('from geometry_msgs.msg import PoseStamped, Point, Quaternion', 'from geometry_msgs.msg import PoseStamped, Point, Quaternion, Twist\nfrom tf.transformations import euler_from_quaternion')

# Rename node
text = text.replace("rospy.init_node('ackermann_sim_node')", "rospy.init_node('move_ugv_curve')")

# Modify Publishers/Subscribers
pub_sub_old = """        # 里程计发布器
        self.odom_pub = rospy.Publisher('/drone0/planning/target_odom', Odometry, queue_size=10)"""
pub_sub_new = """        self.cmd_pub = rospy.Publisher('/ugv_0/cmd_vel', Twist, queue_size=10)
        self.odom_sub = rospy.Subscriber('/ugv_0/odom', Odometry, self.odom_cb)
        self.has_odom = False
        self.last_odom_msg = None"""
text = text.replace(pub_sub_old, pub_sub_new)

# Modify Topic names
text = text.replace("'/drone0/planning/target_path'", "'/ugv_0/planning/target_path'")
text = text.replace("'/drone0/planning/ref_path'", "'/ugv_0/planning/ref_path'")

# Add odom_cb BEFORE update()
odom_cb_code = """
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
"""
text = text.replace("    def update(self, event):", odom_cb_code)

# Replace the Kinematic update & Odom publishing in update()
kinematics_old = """        # --- 阿克曼运动学更新 (Ackermann Kinematics Update) ---
        dt = 0.02
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.yaw += (self.v / self.L) * math.tan(delta) * dt
        self.yaw = (self.yaw + math.pi) % (2 * math.pi) - math.pi
        
        # --- 组装并发布里程计 ---
        odom = Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = "world"
        odom.child_frame_id = "car_body"
        
        odom.pose.pose.position = Point(self.x, self.y, self.z) 
        q = quaternion_from_euler(0, 0, self.yaw)
        odom.pose.pose.orientation = Quaternion(*q)
        
        odom.twist.twist.linear.x = self.v
        odom.twist.twist.angular.z = (self.v / self.L) * math.tan(delta)
        
        self.odom_pub.publish(odom)

        # --- 记录并发布轨迹 Path ---
        # 组装 PoseStamped 放入 Path 的列表中
        pose_stamped = PoseStamped()
        pose_stamped.header = odom.header
        pose_stamped.pose = odom.pose.pose"""

kinematics_new = """        # --- 发布 Twist 控制指令 ---
        cmd = Twist()
        cmd.linear.x = self.v
        cmd.angular.z = (self.v / self.L) * math.tan(delta) if self.L > 0 else 0.0
        self.cmd_pub.publish(cmd)

        if not self.has_odom:
            return

        # --- 记录并发布轨迹 Path ---
        pose_stamped = PoseStamped()
        pose_stamped.header = self.last_odom_msg.header
        pose_stamped.pose = self.last_odom_msg.pose.pose"""
text = text.replace(kinematics_old, kinematics_new)

# Class rename
text = text.replace("class AckermannSim:", "class MoveCurveUGV:")
text = text.replace("node = AckermannSim()", "node = MoveCurveUGV()")

with open('/home/hzh/catkin_ws/src/Fast-Perching/src/planning/scripts/move_ugv_curve.py', 'w') as f:
    f.write(text)

