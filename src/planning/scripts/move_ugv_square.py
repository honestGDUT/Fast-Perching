#!/usr/bin/env python3
import rospy
import time
import tf
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from math import sqrt, pow, pi, atan2

class MoveSquareUGV:
    def __init__(self):
        rospy.init_node('move_ugv_square', anonymous=True)
        
        # Publisher to control the UGV (catvehicle usually uses namespace/cmd_vel)
        self.cmd_pub = rospy.Publisher('/ugv_0/cmd_vel', Twist, queue_size=10)
        
        # Subscriber to get feedback
        self.odom_sub = rospy.Subscriber('/ugv_0/odom', Odometry, self.odom_callback)
        
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.received_odom = False
        
        self.rate = rospy.Rate(20) # 20Hz control loop
        
        # Parameters
        self.side_length = 20.0  # meters
        self.straight_speed = 0.788 # m/s
        self.turn_speed = 0.7    # m/s (Ackermann vehicle must move to turn)
        self.turn_cmd_w = 0.5    # rad/s (steering command)
        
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
        self.received_odom = True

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
        # Wait for odom
        rospy.loginfo("Waiting for /ugv_0/odom...")
        while not self.received_odom and not rospy.is_shutdown():
            self.rate.sleep()
        rospy.loginfo("Odom received. Starting Square Trajectory.")
        
        # Give some time to stabilize
        time.sleep(1.0)

        for side in range(4):
            if rospy.is_shutdown():
                break
                
            rospy.loginfo(f"--- Side {side+1}/4: Straight {self.side_length}m ---")
            
            # --- 1. Straight Line ---
            start_x = self.current_x
            start_y = self.current_y
            
            while not rospy.is_shutdown():
                # Calculate distance moved
                dx = self.current_x - start_x
                dy = self.current_y - start_y
                dist = sqrt(dx*dx + dy*dy)
                
                if dist >= self.side_length:
                    break
                
                cmd = Twist()
                cmd.linear.x = self.straight_speed
                cmd.angular.z = 0.0
                self.cmd_pub.publish(cmd)
                self.rate.sleep()
            
            # --- 2. Turn 90 Degrees (Left) ---
            # Ideally turn 90 degrees relative to start of turn
            rospy.loginfo(f"--- Corner {side+1}/4: Turning 90 deg Left ---")
            
            start_yaw = self.current_yaw
            target_yaw_diff = pi / 2.0
            
            while not rospy.is_shutdown():
                # Current diff
                angle_moved = self.normalize_angle(self.current_yaw - start_yaw)
                
                # Check if we turned enough (using abs to handle potential wraparound logic if simplistic)
                # Here we expect positive increment (Left turn)
                if angle_moved >= target_yaw_diff - 0.05: # 0.05 tolerance
                    break
                
                cmd = Twist()
                cmd.linear.x = self.turn_speed # must move to turn
                cmd.angular.z = self.turn_cmd_w
                self.cmd_pub.publish(cmd)
                self.rate.sleep()
            
            # Brief pause to settle steering? (Optional)
            
        rospy.loginfo("Trajectory Finished. Stopping.")
        self.stop()

if __name__ == '__main__':
    try:
        node = MoveSquareUGV()
        # Give publisher time to connect
        time.sleep(1.0)
        node.run()
    except rospy.ROSInterruptException:
        pass
