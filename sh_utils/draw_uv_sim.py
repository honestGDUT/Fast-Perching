#!/usr/bin/env python3
import rospy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from geometry_msgs.msg import PointStamped
import threading

class UVSimTracker:
    def __init__(self):
        rospy.init_node('uv_sim_tracker', anonymous=True)
        
        self.uv_history = []
        self.lock = threading.Lock()
        
        # In simulation, TrajOpt publishes the optimal u-v path it's calculating directly.
        # We can just subscribe to it! No MAVROS needed!
        self.sub = rospy.Subscriber("/drone0/planning/perception/uv_px", PointStamped, self.uv_cb)
        
        # Same bounds from the C++ code
        self.cam_fx = rospy.get_param('/drone0/planning/cam_fx', 320.0)
        self.cam_fy = rospy.get_param('/drone0/planning/cam_fy', 320.0)
        self.cam_cx = rospy.get_param('/drone0/planning/cam_cx', 320.0)
        self.cam_cy = rospy.get_param('/drone0/planning/cam_cy', 240.0)

    def uv_cb(self, msg):
        with self.lock:
            # TrajOpt puts z in x_cam (depth). If it's < 0, target is behind camera.
            print(f"Received point: x={msg.point.x}, y={msg.point.y}, z={msg.point.z}"); if msg.point.z > 0:
                self.uv_history.append((msg.point.x, msg.point.y))
                
                # Keep history 
                if len(self.uv_history) > 1000:
                    self.uv_history.pop(0)

tracker = UVSimTracker()

fig, ax = plt.subplots(figsize=(8,6))
ax.set_xlim(0, 640)
ax.set_ylim(480, 0) # Image coordinates (0,0) at top-left
ax.set_aspect('equal')
ax.set_title("Target U-V Trajectory from TrajOpt (Pure Sim)")
ax.set_xlabel("U (pixels)")
ax.set_ylabel("V (pixels)")
ax.grid(True, linestyle='--', alpha=0.5)

ax.axhline(240, color='r', linestyle='-', alpha=0.3)
ax.axvline(320, color='r', linestyle='-', alpha=0.3)

import matplotlib.patches as patches
# Default bounds of 0.82 and 0.64
width = tracker.cam_fx * 0.82 * 2
height = tracker.cam_fy * 0.64 * 2
rect = patches.Rectangle((tracker.cam_cx - width/2, tracker.cam_cy - height/2), 
                         width, height, 
                         linewidth=2, edgecolor='g', facecolor='none', alpha=0.3, label='Virtual FOV Limits')
ax.add_patch(rect)

scatter, = ax.plot([], [], 'b-', linewidth=1.2, marker='.', markersize=2, label='Optmized U-V Track')
current_pt, = ax.plot([], [], 'ro', markersize=6, label='Current Point')

ax.legend(loc='lower right')

def update(frame):
    with tracker.lock:
        if len(tracker.uv_history) == 0:
            return scatter, current_pt
            
        data = np.array(tracker.uv_history)
        scatter.set_data(data[:, 0], data[:, 1])
        current_pt.set_data(data[-1, 0], data[-1, 1])

    return scatter, current_pt

ani = animation.FuncAnimation(fig, update, interval=100, blit=True)

print("\n--- Live TrajOpt U-V Simulation Visualization Running ---")
print("Subscribe to /drone0/planning/perception/uv_px")
plt.show()
