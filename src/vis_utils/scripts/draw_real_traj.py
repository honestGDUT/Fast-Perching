#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from mavros_msgs.msg import State  # 新增引用

class TrajectoryDrawer:
    def __init__(self):
        rospy.init_node('real_trajectory_drawer')
        
        # 允许通过参数修改目标显示的 Frame ID，默认为 world
        self.target_frame = rospy.get_param('~target_frame', 'world')
        
        # 定义 Path 发布器
        self.path_pub = rospy.Publisher('/vis/real_trajectory', Path, queue_size=10)
        
        # 新增：无人机状态变量
        self.is_armed = False

        # 新增：订阅 MAVROS 状态信息
        self.state_sub = rospy.Subscriber('/iris_0/mavros/state', State, self.state_cb)
        
        # 订阅无人机真实位姿
        self.pose_sub = rospy.Subscriber('/iris_0/mavros/local_position/pose', PoseStamped, self.pose_cb)
        
        self.path_poses = []
        
        rospy.loginfo("Real Trajectory Drawer Initialized.")
        rospy.loginfo("Waiting for data on /iris_0/mavros/local_position/pose ...")
        rospy.loginfo("Target Frame ID set to: '{}'".format(self.target_frame))
    
    # 新增：状态回调函数
    def state_cb(self, msg):
        previous_state = self.is_armed
        self.is_armed = msg.armed
        
        # 如果从解锁变为加锁，打印提示（可选：如果要清空轨迹，也可以在这里清空）
        if previous_state and not self.is_armed:
            rospy.loginfo("Drone Disarmed. Stopped recording trajectory.")
            
        # 如果从加锁变解锁，可以在这里决定是否清空之前的轨迹，方便开始新的一轮记录
        if not previous_state and self.is_armed:
            rospy.loginfo("Drone Armed. Started recording trajectory.")
            self.path_poses = [] # 可选：每次解锁重新开始画线
        
    def pose_cb(self, msg):
        # 如果无人机未解锁，直接返回，不记录也不发布
        if not self.is_armed:
            return

        # 即使 mavros 发出的可能是 map/odom，我们也强制改为设定的 target_frame (如 world)
        # 这样只要 RViz 里的 Fixed Frame 是 world，就能直接显示出来
        msg.header.frame_id = self.target_frame
        
        # 累积位姿
        self.path_poses.append(msg)
        
        # 限制长度，防止内存溢出 (保留最近 5000 个点)
        if len(self.path_poses) > 5000:
            self.path_poses.pop(0)

        # 构建并发布 Path 消息
        path_msg = Path()
        path_msg.header.stamp = rospy.Time.now()
        path_msg.header.frame_id = self.target_frame
        path_msg.poses = self.path_poses
            
        self.path_pub.publish(path_msg)

if __name__ == '__main__':
    try:
        drawer = TrajectoryDrawer()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass