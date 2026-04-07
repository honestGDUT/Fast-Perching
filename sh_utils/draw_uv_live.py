#!/usr/bin/env python3
import rospy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from nav_msgs.msg import Odometry
from mavros_msgs.msg import State
import tf.transformations as tf_trans
import threading

class UVTracker:
    def __init__(self):
        rospy.init_node('uv_tracker', anonymous=True)
        
        self.cam_fx = rospy.get_param('/planning/cam_fx', 320.0)
        self.cam_fy = rospy.get_param('/planning/cam_fy', 320.0)
        self.cam_cx = rospy.get_param('/planning/cam_cx', 320.0)
        self.cam_cy = rospy.get_param('/planning/cam_cy', 240.0)
        
        # Load drone camera extrinsics
        roll = rospy.get_param('/planning/R_bc_roll', 0.0)
        pitch = rospy.get_param('/planning/R_bc_pitch', 1.57079632679)
        yaw = rospy.get_param('/planning/R_bc_yaw', 0.0)
        
        # Extrinsic xyz (static frame r,p,y axes) corresponds to sxyz
        q_ext = tf_trans.quaternion_from_euler(roll, pitch, yaw, axes='sxyz')
        # We need the inverse rotation matrix
        self.R_bc_inv = tf_trans.quaternion_matrix(q_ext)[:3, :3].T
        
        self.t_bc = np.array([rospy.get_param('/planning/t_bc_x', 0.0),
                              rospy.get_param('/planning/t_bc_y', 0.0),
                              rospy.get_param('/planning/t_bc_z', 0.0)])
                              
        self.drone_pos = None
        self.drone_R_inv = None
        self.car_pos = None
        
        self.is_armed = False
        self.uv_history = []
        self.lock = threading.Lock()
        
        rospy.Subscriber("/iris_0/mavros/state", State, self.state_cb)
        rospy.Subscriber("/iris_0/mavros/local_position/odom", Odometry, self.drone_cb)
        rospy.Subscriber("/ugv_0/odom", Odometry, self.car_cb)

    def state_cb(self, msg):
        with self.lock:
            # When drone transitions from armed to disarmed, 
            # we can stop adding points. It will freeze the last trajectory.
            self.is_armed = msg.armed
            if not self.is_armed and len(self.uv_history) > 0:
                rospy.loginfo_once("Drone disarmed. Pausing UV drawing to prevent drift showing up.")

    def drone_cb(self, msg):
        with self.lock:
            self.drone_pos = np.array([msg.pose.pose.position.x, 
                                       msg.pose.pose.position.y, 
                                       msg.pose.pose.position.z])
            q = [msg.pose.pose.orientation.x,
                 msg.pose.pose.orientation.y,
                 msg.pose.pose.orientation.z,
                 msg.pose.pose.orientation.w]
            self.drone_R_inv = tf_trans.quaternion_matrix(q)[:3, :3].T
            self._update_uv()

    def car_cb(self, msg):
        with self.lock:
            self.car_pos = np.array([msg.pose.pose.position.x, 
                                     msg.pose.pose.position.y, 
                                     msg.pose.pose.position.z])

    def _update_uv(self):
        if self.drone_pos is None or self.drone_R_inv is None or self.car_pos is None:
            return
            
        # Stop plotting new points when locked/disarmed
        if not self.is_armed and len(self.uv_history) > 0:
            return

        p_w = self.drone_pos
        o_w = self.car_pos
        
        # Map target in world to body frame (Qb = R_wb^T * (ow - pw))
        Q_b = self.drone_R_inv.dot(o_w - p_w)
        
        # Transform to camera frame (Qc = R_bc^T * (Qb - t_bc))
        Q_c = self.R_bc_inv.dot(Q_b - self.t_bc)
        
        x, y, z = Q_c[0], Q_c[1], Q_c[2]
        
        # In this code's camera model, +x is depth
        if x > 1e-3: 
            u = self.cam_fx * (y / x) + self.cam_cx
            v = self.cam_fy * (z / x) + self.cam_cy
            self.uv_history.append((u, v))
            
            # Keep history to last 500 frames (~10 seconds at 50Hz)
            if len(self.uv_history) > 500:
                self.uv_history.pop(0)

tracker = UVTracker()

fig, ax = plt.subplots(figsize=(8,6))
ax.set_xlim(0, 640)
ax.set_ylim(480, 0) # Image coordinates (0,0) at top-left
ax.set_aspect('equal')
ax.set_title("Target True U-V Trajectory in Camera View")
ax.set_xlabel("U (pixels)  ->  Roll (Y-axis error)")
ax.set_ylabel("V (pixels)  ->  Pitch (Z-axis error)")
ax.grid(True, linestyle='--', alpha=0.5)

# Center crosshair
ax.axhline(240, color='r', linestyle='-', alpha=0.3)
ax.axvline(320, color='r', linestyle='-', alpha=0.3)

# FOV boundaries corresponding to uv_norm <= 0.82 and 0.64
import matplotlib.patches as patches
rect = patches.Rectangle((320 - 320*0.82, 240 - 320*0.64), 320*0.82*2, 320*0.64*2, 
                         linewidth=2, edgecolor='g', facecolor='none', alpha=0.3, label='Virtual FOV Limits')
ax.add_patch(rect)

scatter, = ax.plot([], [], 'b-', linewidth=1.2, marker='.', markersize=2, label='Target U-V Track')
current_pt, = ax.plot([], [], 'ro', markersize=6, label='Current Target Pos')

ax.legend(loc='lower right')

def update(frame):
    with tracker.lock:
        if len(tracker.uv_history) == 0:
            return scatter, current_pt
            
        data = np.array(tracker.uv_history)
        scatter.set_data(data[:, 0], data[:, 1])
        current_pt.set_data(data[-1, 0], data[-1, 1])
        
        if not tracker.is_armed:
            ax.set_title("Target True U-V Trajectory in Camera View [DISARMED - FROZEN]")
        else:
            ax.set_title("Target True U-V Trajectory in Camera View [ARMED]")

    return scatter, current_pt

ani = animation.FuncAnimation(fig, update, interval=100, blit=False)

print("\n--- Live Camera U-V Visualization Running ---")
print("Trigger your trajectory in another terminal to watch the target move in the FOV!")
plt.show()
