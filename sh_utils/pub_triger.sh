#!/bin/bash

# 同时在后台发布触发无人机命令（精简的同行字典格式）
rostopic pub -1 /move_ugv_curve/start std_msgs/Empty "{}"

sleep 3

rostopic pub -1 /triger geometry_msgs/PoseStamped "{header: {frame_id: 'world'}, pose: {position: {x: 0.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}" 






