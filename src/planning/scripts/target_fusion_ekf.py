#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
import message_filters
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, Point
from cv_bridge import CvBridge, CvBridgeError
import tf

class TargetFusionEKF:
    def __init__(self):
        rospy.init_node('target_fusion_ekf', anonymous=True)

        # -- Parameters --
        self.camera_frame = "iris_0/depth_camera_link" # Need to verify typical frame name
        self.world_frame = "map"         # Need to verify typical global frame
        
        # EKF State: [x, y, z, vx, vy, vz]
        self.x = np.zeros((6, 1))
        self.P = np.eye(6) * 100.0
        
        # Process Noise
        self.Q = np.eye(6) * 0.1
        
        # Measurement Noise
        # GPS is usually accurate but drift-free
        self.R_gps = np.eye(3) * 0.5 
        # Vision depth is noisier, especially at distance
        self.R_vis = np.eye(3) * 2.0 

        self.last_time = rospy.Time.now()

        self.bridge = CvBridge()
        self.tf_listener = tf.TransformListener()
        
        # KCF Tracker
        # self.tracker = cv2.TrackerKCF_create()
        # CSRT Tracker (Better scale adaptation)
        self.tracker = cv2.TrackerCSRT_create()
        self.tracker_initialized = False
        self.bbox = None # (x, y, w, h)
        
        # Camera Intrinsics (Default, will update from topic)
        self.fx = 565.6
        self.fy = 565.6
        self.cx = 320.5
        self.cy = 240.5
        self.intrinsics_received = False

        # -- Subscribers --
        
        # 1. Camera Info
        self.sub_info = rospy.Subscriber("/camera/depth/camera_info", CameraInfo, self.info_callback)
        
        # 2. Sync RGB and Depth
        self.sub_rgb = message_filters.Subscriber("/camera/rgb/image_raw", Image)
        self.sub_depth = message_filters.Subscriber("/camera/depth/image_raw", Image)
        
        self.ts = message_filters.ApproximateTimeSynchronizer([self.sub_rgb, self.sub_depth], 10, 0.1)
        self.ts.registerCallback(self.rgb_depth_callback)
        
        # 3. GPS (UGV Odom)
        self.sub_gps = rospy.Subscriber("/ugv_0/odom", Odometry, self.gps_callback)
        
        # -- Publishers --
        self.pub_state = rospy.Publisher("/target/ekf_state", Odometry, queue_size=10)
        self.pub_vis_meas = rospy.Publisher("/target/vision_measurement", Point, queue_size=10)
        self.pub_vis = rospy.Publisher("/target/tracker_debug", Image, queue_size=1)

        rospy.loginfo("TargetFusionEKF Initialized.")

    def info_callback(self, msg):
        if not self.intrinsics_received:
            # P is K with projection, usually [fx, 0, cx, Tx, 0, fy, cy, Ty, 0, 0, 1, 0]
            self.fx = msg.P[0]
            self.cx = msg.P[2]
            self.fy = msg.P[5]
            self.cy = msg.P[6]
            # self.camera_frame = msg.header.frame_id # Keep the manually set frame
            self.intrinsics_received = True
            rospy.loginfo(f"Camera Intrinsics Received: fx={self.fx}, fy={self.fy}, cx={self.cx}, cy={self.cy}, frame={self.camera_frame}")
            self.sub_info.unregister() # Only need once

    def predict(self, current_time):
        dt = (current_time - self.last_time).to_sec()
        if dt < 0:
            self.last_time = current_time
            return
            
        self.last_time = current_time
        
        # F matrix - Constant Velocity
        # x' = x + vx*dt
        F = np.eye(6)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        
        # Prediction
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

    def update(self, z, R):
        # H matrix - Measure Position [x, y, z]
        H = np.zeros((3, 6))
        H[0, 0] = 1
        H[1, 1] = 1
        H[2, 2] = 1
        
        # Innovation
        y = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        
        self.x = self.x + K @ y
        I = np.eye(6)
        self.P = (I - K @ H) @ self.P
        
    def gps_callback(self, msg):
        # Predict first
        self.predict(msg.header.stamp)
        
        # Get GPS measurement
        # Ideally we should ensure GPS is in 'world_frame'
        # Assume /ugv_0/odom poses are already in world/map frame
        
        z_gps = np.array([
            [msg.pose.pose.position.x],
            [msg.pose.pose.position.y],
            [msg.pose.pose.position.z]
        ])
        
        self.update(z_gps, self.R_gps)
        self.publish_state(msg.header.stamp)

    def rgb_depth_callback(self, rgb_msg, depth_msg):
        # 1. Update Tracker
        try:
            cv_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
            cv_depth = self.bridge.imgmsg_to_cv2(depth_msg, "32FC1") # Assuming float depth in meters
        except CvBridgeError as e:
            rospy.logerr(e)
            return

        # Check for NaN in depth and replace/mask
        if np.isnan(cv_depth).any():
             cv_depth = np.nan_to_num(cv_depth)

        # Initialize Tracker if not done (interaction logic)
        if not self.tracker_initialized:
            # Simple interaction: select center of screen for demo, or wait for key
            # Since this is a node, keyboard interaction is tricky without cv2.imshow blocking
            # We will use a simple heuristic: Assume target is initially at image center 
            # Or scan for a generic blob.
            # To make it usable: We'll publish the image and wait for a command, 
            # BUT for now let's try to Auto-Initialize on the center 100x100 pixels 
            # assuming the user points the drone at the target at start.
            
            # center_w = cv_rgb.shape[1] // 2
            # center_h = cv_rgb.shape[0] // 2
            # roi = (center_w - 50, center_h - 50, 100, 100)
            
            # Using the Key press logic from previous request will be hard if this runs in BG.
            # Let's rely on a predefined init or search.
            # For simplicity: Re-implement the 'S' key logic using cv2.imshow which runs locally
            
            cv2.putText(cv_rgb, "Select ROI and press SPACE", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            cv2.imshow("Tracker Display", cv_rgb)
            key = cv2.waitKey(1)
            
            if key == 32 or key == ord('s'): # Space or S
                 roi = cv2.selectROI("Tracker Display", cv_rgb, fromCenter=False, showCrosshair=True)
                 if roi[2] > 0 and roi[3] > 0:
                     self.tracker.init(cv_rgb, roi)
                     self.tracker_initialized = True
                     # Window kept open for tracking view
            return
            
        # Update Tracker
        success, bbox = self.tracker.update(cv_rgb)
        
        if success:
            x, y, w, h = [int(v) for v in bbox]
            
            # Draw bbox
            cv2.rectangle(cv_rgb, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # 2. Get Depth
            cx = x + w//2
            cy = y + h//2
            
            # Safe bounds
            cx = max(0, min(cx, cv_depth.shape[1]-1))
            cy = max(0, min(cy, cv_depth.shape[0]-1))
            
            # Get median depth in a small window to be robust to noise
            window_size = 5
            d_min_x = max(0, cx - window_size)
            d_max_x = min(cv_depth.shape[1], cx + window_size)
            d_min_y = max(0, cy - window_size)
            d_max_y = min(cv_depth.shape[0], cy + window_size)
            
            depth_roi = cv_depth[d_min_y:d_max_y, d_min_x:d_max_x]
            valid_depths = depth_roi[depth_roi > 0.1] # Filter min distance
            
            if len(valid_depths) > 0:
                depth = np.median(valid_depths)
                
                # 3. Back-project to Camera Frame Point (X, Y, Z)
                # Z = depth
                # X = (u - cx) * Z / fx
                # Y = (v - cy) * Z / fy
                
                P_cam = Point()
                P_cam.z = float(depth)
                P_cam.x = (cx - self.cx) * depth / self.fx
                P_cam.y = (cy - self.cy) * depth / self.fy
                
                # 4. Transform to World Frame
                try:
                    # We need the transform at the exact time of the image, 
                    # but we might just use the latest available if lookup fails
                    self.tf_listener.waitForTransform(self.world_frame, self.camera_frame, rgb_msg.header.stamp, rospy.Duration(0.1))
                    (trans, rot) = self.tf_listener.lookupTransform(self.world_frame, self.camera_frame, rgb_msg.header.stamp)
                    
                    # Apply Transform R*p + t
                    # Construct matrix
                    T = self.tf_listener.fromTranslationRotation(trans, rot)
                    
                    p_vec = np.array([P_cam.x, P_cam.y, P_cam.z, 1.0])
                    p_world = T @ p_vec

                    # Publish raw vision measurement
                    meas_msg = Point()
                    meas_msg.x = p_world[0]
                    meas_msg.y = p_world[1]
                    meas_msg.z = p_world[2]
                    self.pub_vis_meas.publish(meas_msg)
                    
                    # 5. Update EKF
                    self.predict(rgb_msg.header.stamp)
                    
                    z_vis = np.array([
                        [p_world[0]],
                        [p_world[1]],
                        [p_world[2]]
                    ])
                    # Higher uncertainty for visual depth at range
                    self.update(z_vis, self.R_vis)
                    
                    self.publish_state(rgb_msg.header.stamp)
                    
                except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as ex:
                    rospy.logwarn("TF Error: " + str(ex))
            
        # Debug Image
        try:
            self.pub_vis.publish(self.bridge.cv2_to_imgmsg(cv_rgb, "bgr8"))
        except:
             pass
        
        # Local Display
        cv2.imshow("Tracker Display", cv_rgb)
        cv2.waitKey(1)

    def publish_state(self, stamp):
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.world_frame
        
        msg.pose.pose.position.x = self.x[0,0]
        msg.pose.pose.position.y = self.x[1,0]
        msg.pose.pose.position.z = self.x[2,0]
        
        msg.twist.twist.linear.x = self.x[3,0]
        msg.twist.twist.linear.y = self.x[4,0]
        msg.twist.twist.linear.z = self.x[5,0]
        
        # Flatten Covariance
        P_flat = np.zeros(36)
        # We only have 6x6, Odom is 6x6 pose + 6x6 twist
        # Mapping P (pos, vel) to Odom (Pos, Twist) covariance blocks
        
        # P[0..2, 0..2] -> Pose Covariance
        # P[3..5, 3..5] -> Twist Covariance
        
        # Simple copy for diagonal blocks
        P_val = self.P.flatten() # This is incorrect mapping for 6x6->36
        
        # Fill msg.pose.covariance (36 float)
        # indices 0, 7, 14, 21, 28, 35 are diags
        # This is strictly pos(3)+rot(3), EKF checks pos(3)
        # We leave rot cov as 0
        
        msg.pose.covariance[0] = self.P[0,0] # x
        msg.pose.covariance[7] = self.P[1,1] # y
        msg.pose.covariance[14] = self.P[2,2] # z
        
        msg.twist.covariance[0] = self.P[3,3] # vx
        msg.twist.covariance[7] = self.P[4,4] # vy
        msg.twist.covariance[14] = self.P[5,5] # vz
        
        self.pub_state.publish(msg)

if __name__ == '__main__':
    try:
        node = TargetFusionEKF()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
