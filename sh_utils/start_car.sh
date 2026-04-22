#!/bin/bash

# 同时在后台发布启动小车命令
rostopic pub -1 /target/ackermann_sim_node/start std_msgs/Empty "{}" 