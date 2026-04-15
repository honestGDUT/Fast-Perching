#!/usr/bin/env python3
import rospy
import time
import tf
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Empty
from math import sqrt, pow, pi, atan2, sin

class MoveCurveUGV:
    def __init__(self):
        rospy.init_node('move_ugv_curve', anonymous=True)
        
        self.cmd_pub = rospy.Publisher('/ugv_0/cmd_vel', Twist, queue_size=10)
        self.odom_sub = rospy.Subscriber('/ugv_0/odom', Odometry, self.odom_callback)
        self.mode_sub = rospy.Subscriber('/ugv_0/speed_mode', String, self.mode_callback)
        self.home_sub = rospy.Subscriber('/ugv_0/return_home', Empty, self.home_callback)
        
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.received_odom = False
        
        self.start_x = None
        self.start_y = None
        self.start_yaw = None
        
        self.returning_home = False
        self.mission_start_time = 0.0
        
        self.rate = rospy.Rate(50) # 50Hz control loop
        
        # Parameters from launch file
        self.speed_mode = rospy.get_param('~speed_mode', 'circle') # 'circle', 's_curve'
        self.cruise_speed = rospy.get_param('~cruise_speed', 1.0)
        self.turn_radius = rospy.get_param('~turn_radius', 3.0) 
        
        # for s_curve
        self.s_curve_period = rospy.get_param('~s_curve_period', 10.0) 

        self.home_kp = rospy.get_param('~home_kp', 1.0)
        self.home_ka = rospy.get_param('~home_ka', 2.0)
        self.max_home_speed = rospy.get_param('~max_home_speed', 1.5)
        self.max_home_w = rospy.get_param('~max_home_w', 1.0)
        self.home_reached_tol = rospy.get_param('~home_reached_tol', 0.2)

    def odom_callback(self, msg):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        
        quaternion = (
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w
        )
        euler = tf.transformations.euler_from_quaternion(quaternion)
        self.current_yaw = euler[2]
        
        if not self.received_odom:
            self.start_x = self.current_x
            self.start_y = self.current_y
            self.start_yaw = self.current_yaw
            self.received_odom = True

    def mode_callback(self, msg):
        self.speed_mode = msg.data
        rospy.loginfo(f"Curve Speed mode switched to: {self.speed_mode}")
        self.mission_start_time = rospy.Time.now().to_sec()

    def home_callback(self, msg):
        self.returning_home = True
        rospy.loginfo("Return home command received!")

    def normalize_angle(self, angle):
        while angle > pi:
            angle -= 2 * pi
        while angle < -pi:
            angle += 2 * pi
        return angle

    def stop(self):
        cmd = Twist()
        self.cmd_pub.publish(cmd)

    def run(self):
        rospy.loginfo("Waiting for /ugv_0/odom...")
        while not self.received_odom and not rospy.is_shutdown():
            self.rate.sleep()
        rospy.loginfo(f"Odom received. Start Position: ({self.start_x:.2f}, {self.start_y:.2f}), Yaw: {self.start_yaw:.2f}")
        self.mission_start_time = rospy.Time.now().to_sec()

        while not rospy.is_shutdown():
            cmd = Twist()
            
            if not self.returning_home:
                t = rospy.Time.now().to_sec() - self.mission_start_time
                v = self.cruise_speed
                w = 0.0
                
                if self.speed_mode == 'circle':
                    # v = r * w => w = v / r
                    w = v / self.turn_radius
                elif self.speed_mode == 's_curve': # 正弦变曲率运动，形成S形
                    # w 随时间呈正弦变化
                    w = (v / self.turn_radius) * sin(2 * pi * t / self.s_curve_period)
                else:
                    w = 0.0 # line
                
                cmd.linear.x = v
                cmd.angular.z = w
                
            else: # returning_home == True
                dx = self.start_x - self.current_x
                dy = self.start_y - self.current_y
                dist = sqrt(dx*dx + dy*dy)
                
                if dist > self.home_reached_tol:
                    angle_to_goal = atan2(dy, dx)
                    angle_diff = self.normalize_angle(angle_to_goal - self.current_yaw)
                    
                    v = self.home_kp * dist
                    if v > self.max_home_speed:
                        v = self.max_home_speed
                        
                    if abs(angle_diff) > pi/2:
                        v = -v
                        angle_to_goal = self.normalize_angle(angle_to_goal + pi)
                        angle_diff = self.normalize_angle(angle_to_goal - self.current_yaw)
                    
                    w = self.home_ka * angle_diff
                    if w > self.max_home_w:
                        w = self.max_home_w
                    elif w < -self.max_home_w:
                        w = -self.max_home_w
                        
                    cmd.linear.x = v
                    cmd.angular.z = w
                else:
                    angle_diff = self.normalize_angle(self.start_yaw - self.current_yaw)
                    if abs(angle_diff) > 0.05:
                        w = self.home_ka * angle_diff
                        if w > self.max_home_w:
                            w = self.max_home_w
                        elif w < -self.max_home_w:
                            w = -self.max_home_w
                            
                        cmd.linear.x = 0.0 
                        cmd.angular.z = w
                    else:
                        cmd.linear.x = 0.0
                        cmd.angular.z = 0.0
            
            self.cmd_pub.publish(cmd)
            self.rate.sleep()

if __name__ == '__main__':
    try:
        node = MoveCurveUGV()
        node.run()
    except rospy.ROSInterruptException:
        pass
