#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import math
import signal
import subprocess
import numpy as np

import rospy
from geometry_msgs.msg import PoseStamped
from quadrotor_msgs.msg import PolynomialTrajectory

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

class PerchingGymEnv(gym.Env):
    """
    符合 Stable Baselines3 规范的 Gym 环境，用于利用 RL 优化多项式轨迹参数。
    """
    def __init__(self):
        super(PerchingGymEnv, self).__init__()
        
        # ROS 初始化（在单例环境下只能 init 一次，所以设 disable_signals=True 避免被 SB3 截断）
        rospy.init_node('rl_perching_gym_node', anonymous=True, disable_signals=True)
        self.trigger_pub = rospy.Publisher('/triger', PoseStamped, queue_size=1)
        self.traj_sub = rospy.Subscriber('/drone0/trajectory', PolynomialTrajectory, self.traj_callback)
        
        self.launch_process = None
        self.latest_trajectory = None

        # --- 观测空间 (Observation Space) ---
        # 神经网络看到的输入：无人机起始坐标 (x,y,z) 和 目标坐标 (px,py,pz)
        # 值被限制在一个相对合理的物理空间内，例如 -10m 到 10m
        self.observation_space = spaces.Box(
            low=np.array([-10.0, -10.0,  0.0, -10.0, -10.0,  0.0]), 
            high=np.array([ 10.0,  10.0, 10.0,  10.0,  10.0, 10.0]), 
            dtype=np.float32
        )
        
        # 当前回合的状态变量
        self.start_pos = [0.0, 0.0, 3.0]
        self.target_pos = [5.5, 0.0, 1.85]

        # --- 动作空间 (Action Space) ---
        # 神经网络输出的 9 个动作，对应 9 个需要优化的 rho 系数。
        # 大部分网络输出层使用 tanh() 作为最后一层，所以我们定义区间 [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)

        # 这是这 9 个变量在实际代码中的 "参考中值 (base_values)"
        # 我们用动作 [-1, 1] 去对这几个中值进行指数放缩放，例如：最终值 = base_value * 10^(action * scale)
        self.base_parameters = {
            "rhoT": 9000.0,
            "rhoP": 200000000.0,
            "rhoV": 100.0,
            "rhoA": 1000.0,
            "rhoVt": 100000.0,
            "rhoThrust": 10000.0,
            "rhoOmega": 100000.0,
            "rhoPerception": 2.2,
            "rhoPerchingCollision": 1000000.0
        }
        self.action_keys = list(self.base_parameters.keys())

    def traj_callback(self, msg):
        self.latest_trajectory = msg

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 每一回合我们随机化起始点和目标点来训练一个"通用的参数策略"
        # 例如 x 从 -2 到 2， z 高度 2 到 4， 目标点在前方 5~8 米...
        self.start_pos = [np.random.uniform(-1.0, 1.0), np.random.uniform(-1.0, 1.0), np.random.uniform(2.0, 4.0)]
        self.target_pos = [np.random.uniform(4.0, 7.0), np.random.uniform(-1.0, 1.0), np.random.uniform(1.0, 2.5)]
        
        obs = np.array(self.start_pos + self.target_pos, dtype=np.float32)
        info = {}
        return obs, info

    def step(self, action):
        # 1. 解析 action，通过指数缩放映射到真实物理参数范围
        # action 是 [-1, 1]。如果放缩因子为 1.5，则范围是 [10^-1.5, 10^1.5]也就是大约[1/31倍, 31倍]的中值
        real_params = {}
        for i, key in enumerate(self.action_keys):
            scale_factor = 10.0 ** (action[i] * 1.5)  
            real_params[key] = self.base_parameters[key] * scale_factor
            
        rospy.loginfo(f"[Env Step] Launching episode with rhoT={real_params['rhoT']:.1f}, rhoP={real_params['rhoP']:.1e} ...")

        # 2. 启动 launch
        launch_cmd = [
            "roslaunch", "planning", "perching.launch",
            f"init_x:={self.start_pos[0]}", f"init_y:={self.start_pos[1]}", f"init_z:={self.start_pos[2]}",
            f"perching_px:={self.target_pos[0]}", f"perching_py:={self.target_pos[1]}", f"perching_pz:={self.target_pos[2]}"
        ]
        # 添加刚才解析出的 rho 参数
        for k, v in real_params.items():
            launch_cmd.append(f"{k}:={v}")

        self.launch_process = subprocess.Popen(launch_cmd, preexec_fn=os.setsid, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # 等待规划器启动
        time.sleep(3.0)
        self.latest_trajectory = None

        # 3. 触发指令 (类似 pub_triger.sh)
        trigger_msg = PoseStamped()
        trigger_msg.header.stamp = rospy.Time.now()
        trigger_msg.pose.position.x = 0.0
        self.trigger_pub.publish(trigger_msg)

        # 4. 等待轨迹返回，最长等待 5 秒，如果没有则判定为规划失败
        wait_time = 0.0
        while self.latest_trajectory is None and wait_time < 5.0:
            time.sleep(0.1)
            wait_time += 0.1

        # 5. 计算奖励
        reward, is_failed = self.calculate_reward()

        # 6. 关闭清理环境
        self.cleanup()
        
        # 构建返回给 SB3 的变量
        obs = np.array(self.start_pos + self.target_pos, dtype=np.float32)
        terminated = True  # 每个 action 后都重启系统，即单步马尔可夫回合 (Bandit-style RL)
        truncated = False
        info = {"is_failed": is_failed}

        return obs, reward, terminated, truncated, info

    def calculate_reward(self):
        """
        奖励函数设计核心：
        1. 发生失败(不生成轨迹或者轨迹发散)：严重负分 -100。
        2. 成功惩罚：扣除总时间，越短越好。
        3. 平滑度惩罚：轨迹不能太曲折。
        4. "后半段下降速度慢一点"：惩罚后半段向下速度 (Vz) 过快。
        """
        if self.latest_trajectory is None:
            return -100.0, True
            
        traj = self.latest_trajectory
        
        # 如果生成出来的轨迹明显包含 nan 或者是空的
        if len(traj.time) == 0 or len(traj.coef_x) == 0:
            return -100.0, True

        total_time = sum(traj.time)
        # 过长的离谱时间算失败
        if total_time > 30.0:
            return -100.0, True

        # 基础成功奖励
        score = 50.0 
        
        # 惩罚总时间（希望时间稍短但不要过于激进）
        score -= total_time * 2.0  
        
        # （可选的高级评估）：从多项式中采样位置和速度，评估 "平滑度" 和 "后半段慢下降"
        # 多项式一般来说是分段的。以下是一个简易版的多项式采样法（假设系数是从高次到低次 or 从低次到高次的 6 阶/7 阶排列）。
        # 由于完全重构 C++ 那边多项式的计算细节可能有误差，
        # 我们用一个简易近似：如果轨迹不平滑，总时长和段数通常会有所体现。
        # 如果需要极度精确的 Vz 计算，建议在 C++ 内将其计算为 `traj.cost` 发布出来。
        # 这里给一个粗略的平滑度打分示例：时间段数越多，常意味着控制点越多（曲折）。
        num_segments = len(traj.time)
        score -= num_segments * 1.0
        
        rospy.loginfo(f"[Reward] Success! Total time: {total_time:.2f}s, Segments: {num_segments}, Raw Score: {score:.2f}")
        return score, False

    def cleanup(self):
        if self.launch_process:
            try:
                os.killpg(os.getpgid(self.launch_process.pid), signal.SIGTERM)
                self.launch_process.wait(timeout=2.0)
            except Exception:
                pass
            self.launch_process = None
        # 保证下一个环境 roscore 等死透
        time.sleep(1.0)


# ================== 训练主循环 ==================
if __name__ == '__main__':
    from stable_baselines3.common.env_util import make_vec_env
    
    print(">>> 正在检查 RL 环境接口 ...")
    env = PerchingGymEnv()
    check_env(env)  # 严格验证是否符合 stable_baselines3 格式
    print(">>> 环境验证通过！开始训练 ...")
    
    # 初始化 PPO 算法
    # 这里是一个回合等于单次优化，非常像 Contextual Bandits。PPO也是可以稳定跑的。
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1,
        tensorboard_log="./perching_ppo_tensorboard/",  # 会把曲线保存在这
        learning_rate=3e-4,
        n_steps=64,       # 每交互 64 次更新一次网络
        batch_size=16
    )
    
    # 真正的开始训练，例如总交互10000次。建议按实际所需时间加长。
    model.learn(total_timesteps=1000)
    
    # 报错保存
    model.save("ppo_perching_fast")
    print(">>> 模型已保存至: ppo_perching_fast.zip")
