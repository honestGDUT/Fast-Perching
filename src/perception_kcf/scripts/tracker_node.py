#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import tf
import sys

class KCFTrackerNode:
    def __init__(self):
        rospy.init_node('kcf_tracker_node', anonymous=True)

        self.bridge = CvBridge()
        # OpenCV Tracker
        # Try different versions of creation (OpenCV version dependent)
        try:
            self.tracker = cv2.TrackerKCF_create()
        except AttributeError:
            try:
                self.tracker = cv2.legacy.TrackerKCF_create()
            except AttributeError:
                rospy.logerr("Could not create KCF Tracker. Check OpenCV version.")
                sys.exit(1)

        self.initialized = False
        self.roi = None
        
        # Parameters
        self.camera_topic = rospy.get_param('~camera_topic', '/iris_0/stereo_camera/left/image_raw')
        self.camera_info_topic = rospy.get_param('~camera_info_topic', '/iris_0/stereo_camera/left/camera_info')
        self.odom_topic = rospy.get_param('~odom_topic', '/mavros/local_position/odom')
        
        # Camera intrinsics (will be updated by camera_info)
        self.fx = 320.0
        self.fy = 320.0
        self.cx = 320.0
        self.cy = 240.0
        self.has_cam_info = False

        # Drone State
        self.drone_pos = None
        self.drone_quat = None

        # Camera Extrinsics (Body to Camera)
        # Default: Downward facing camera (Pitch -90 or +90)
        # Assuming standard NED or similar. Adjust as needed.
        # Check perching.launch: R_bc_pitch = 1.57...
        self.R_bc = np.array([[1, 0, 0],
                              [0, 0, -1],
                              [0, 1, 0]]) # Example rotation
        self.t_bc = np.array([0, 0, 0])

        # Subscribers
        self.image_sub = rospy.Subscriber(self.camera_topic, Image, self.image_callback)
        self.cam_info_sub = rospy.Subscriber(self.camera_info_topic, CameraInfo, self.cam_info_callback)
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback)
        
        # Publishers
        self.pub_pose = rospy.Publisher('/kcf/pose', PoseStamped, queue_size=10)
        self.pub_debug_img = rospy.Publisher('/kcf/debug_image', Image, queue_size=1)

        rospy.loginfo("KCF Tracker Node Started")
        rospy.loginfo("Waiting for images...")

    def cam_info_callback(self, msg):
        self.fx = msg.K[0]
        self.fy = msg.K[4]
        self.cx = msg.K[2]
        self.cy = msg.K[5]
        self.has_cam_info = True

    def odom_callback(self, msg):
        self.drone_pos = np.array([msg.pose.pose.position.x, 
                                   msg.pose.pose.position.y,
                                   msg.pose.pose.position.z])
        self.drone_quat = [msg.pose.pose.orientation.x,
                           msg.pose.pose.orientation.y,
                           msg.pose.pose.orientation.z,
                           msg.pose.pose.orientation.w]

    def image_callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(e)
            return

        if not self.initialized:
            # Initialize Tracker
            # In simulation, we might want to auto-init or wait for user.
            # Here we demonstrate manual selection
            # NOTE: cv2.selectROI is blocking and requires GUI support. 
            # In headless sim, this might fail.
            
            cv2.imshow("Select ROI", cv_image)
            key = cv2.waitKey(1) & 0xFF
            
            # Press 's' to select ROI
            if key == ord('s'):
                self.roi = cv2.selectROI("Select ROI", cv_image, False)
                if self.roi[2] > 0 and self.roi[3] > 0: # w, h > 0
                    self.tracker.init(cv_image, self.roi)
                    self.initialized = True
                    cv2.destroyWindow("Select ROI")
                    rospy.loginfo("KCF Tracker Initialized")
            return

        # Tracking
        success, box = self.tracker.update(cv_image)

        if success:
            (x, y, w, h) = [int(v) for v in box]
            
            # Draw bbox
            cv2.rectangle(cv_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Calculate Center
            u = x + w / 2.0
            v = y + h / 2.0
            
            # Project to 3D if Odometry available
            if self.drone_pos is not None:
                self.publish_3d_pose(u, v, data.header)
        else:
            cv2.putText(cv_image, "Tracking Failed", (100, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

        # Publish Debug Image
        try:
            self.pub_debug_img.publish(self.bridge.cv2_to_imgmsg(cv_image, "bgr8"))
        except CvBridgeError as e:
            rospy.logerr(e)

        # Keep window if running locally
        cv2.imshow("KCF Tracking", cv_image)
        cv2.waitKey(1)

    def publish_3d_pose(self, u, v, header):
        # 2D to 3D Projection assuming flat ground (z=0)
        # Need to implement ray-plane intersection.
        # This is a simplified version or needs TF.
        
        # Ray in Camera Frame
        # z_c is unknown, but direction is:
        ray_c = np.array([(u - self.cx) / self.fx,
                          (v - self.cy) / self.fy,
                          1.0])
        
        # To compute properly we need the full transform chain.
        # Skipping detailed math for brevity, but here is where you'd put:
        # P_world = P_drone + R_drone * (R_cam * (ray * depth))
        # Solve for depth such that P_world.z = 0
        
        # For now, just publish a PoseStamped with dummy Z to indicate valid tracking
        pose_msg = PoseStamped()
        pose_msg.header = header
        
        # Just placeholder logic or use existing vis_utils/planning logic
        pose_msg.pose.position.x = u # Raw pixels for debug if math not implemented
        pose_msg.pose.position.y = v
        pose_msg.pose.position.z = 0 
        
        self.pub_pose.publish(pose_msg)

if __name__ == '__main__':
    try:
        node = KCFTrackerNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
