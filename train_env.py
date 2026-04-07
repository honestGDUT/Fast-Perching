#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import subprocess
import time
import os
import signal
from geometry_msgs.msg import PoseStamped
from quadrotor_msgs.msg import PolynomialTrajectory

class PerchingEnv:
    def __init__(self):
        # 初始化节点
        rospy.init_node('nn_trainer_node', anonymous=True)
        self.trigger_pub = rospy.Publisher('/triger', PoseStamped, queue_size=1)
        self.traj_sub = rospy.Subscriber('/drone0/trajectory', PolynomialTrajectory, self.traj_callback)
        
        self.launch_process = None
        self.latest_trajectory = None

    def traj_callback(self, msg):
        """回调函数：获取规划器生成的轨迹"""
        self.latest_trajectory = msg
        rospy.loginfo("成功接收到生成的轨迹数据！")

    def step(self, action):
        """
        根据动作启动仿真，触发轨迹，等待结果并返回奖励
        """
        # 将神经网络动作解析为对应的 launch 参数
        vmax = action.get("vmax", 3.0)
        rhoP = action.get("rhoP", 200000000.0)
        perching_pz = action.get("perching_pz", 1.85)

        rospy.loginfo(f"开始新的一回合，参数: vmax={vmax}, rhoP={rhoP}, perching_pz={perching_pz}")

        # 1. 启动 launch 文件
        launch_cmd = [
            "roslaunch", 
            "planning", "perching.launch",
            f"vmax:={vmax}",
            f"rhoP:={rhoP}",
            f"perching_pz:={perching_pz}"
        ]
        
        # 使用 preexec_fn=os.setsid 使得可以之后一并杀死整个进程组（包括 RViz 和各个 node）
        self.launch_process = subprocess.Popen(launch_cmd, preexec_fn=os.setsid, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # 等待节点和 RViz 启动完成
        rospy.loginfo("等待环境和 RViz 启动...")
        time.sleep(4.0)
        
        self.latest_trajectory = None

        # 2. 模拟 pub_triger.sh 触发轨迹生成
        rospy.loginfo("触发轨迹生成 /triger")
        trigger_msg = PoseStamped()
        trigger_msg.header.stamp = rospy.Time.now()
        trigger_msg.pose.position.x = 0.0
        trigger_msg.pose.position.y = 0.0
        trigger_msg.pose.position.z = 0.0
        self.trigger_pub.publish(trigger_msg)

        # 等待轨迹规划的结果
        wait_time = 0.0
        while self.latest_trajectory is None and wait_time < 5.0:
            time.sleep(0.1)
            wait_time += 0.1
            
        # 3. 评估轨迹代价/奖励
        reward = self.calculate_reward()

        # 4. 关闭并清理环境
        self.cleanup()
        
        # 组装返回信息
        next_state = self.get_state()
        done = True 
        
        return next_state, reward, done

    def calculate_reward(self):
        """获取奖励（可自定义你的代价函数逻辑）"""
        if self.latest_trajectory is None:
            rospy.logwarn("未能生成有效轨迹（可能是不可行，或者撞机/出界），给予负奖励。")
            return -100.0
            
        # 示例：评估轨迹质量，这里只做一个模拟打分
        # 你可以解析 self.latest_trajectory.coef_x 及其时间和速度等，计算其平滑性、耗时、实际到达位置等
        rospy.loginfo("成功生成轨迹，正在计算 Reward...")
        total_time = sum(self.latest_trajectory.time)
        
        # 假设：轨迹执行时间越短越好，参数给得越激进但不出错，分数越高
        reward = 10.0 / (total_time + 1e-3)
        return reward

    def get_state(self):
        """模拟获取系统状态的函数"""
        return {"dummy_sensor_data": 0.0}

    def cleanup(self):
        """杀死所有通过 roslaunch 启动的子进程"""
        if self.launch_process:
            rospy.loginfo("关闭当前环境，清理进程...")
            os.killpg(os.getpgid(self.launch_process.pid), signal.SIGTERM)
            self.launch_process.wait()
            self.launch_process = None
            time.sleep(1.0) # 留一点时间让系统回收端口

if __name__ == '__main__':
    env = PerchingEnv()
    
    # === 模拟神经网络训练的 Episodes 循环 ===
    episodes = 3
    
    for ep in range(episodes):
        rospy.loginfo(f"====== Episode {ep + 1}/{episodes} ======")
        
        # 这里用模拟的 action 代替网络输出
        # 每轮测试修改一些参数
        mock_action = {
            "vmax": 3.0 + ep * 1.0,           
            "rhoP": 200000000.0,
            "perching_pz": 1.85 - ep * 0.2
        }
        
        _, reward, _ = env.step(mock_action)
        rospy.loginfo(f"Episode {ep + 1} Reward: {reward:.4f}")
        time.sleep(2)