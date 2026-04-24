#pragma once

#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include "planning/ackerman_predictor.h"

namespace planning {

/**
 * @brief AckermannParser 
 * 用于从底层的 nav_msgs::Odometry 原始消息中解析、还原并差分计算出
 * 阿克曼模型专属的全部状态 (包含加速度、前轮转角等隐含信息)。
 * 将该过程从滤波估算器中独立出来，实现数据解耦。
 */
class AckermannParser {
public:
    AckermannParser(double wheelbase = 0.5);
    ~AckermannParser() = default;

    // 设置小车轴距
    void setWheelbase(double wheelbase);

    // 核心函数：输入仿真器发来的原始里程计，更新内置状态
    void processOdom(const nav_msgs::OdometryConstPtr& msg);

    // 获取解析后的完整阿克曼小车状态
    AckermannState getAckermannState() const;

    // 获取解析状态的有效性
    bool isInitialized() const { return initialized_; }

private:
    double wheelbase_;                // 轴距
    AckermannState current_state_;    // 当前维护的完整状态
    // --- 滤波相关 ---
    double alpha_v_ = 0.2; // 低通滤波系数
    double alpha_a_ = 0.2;
    double alpha_yaw_ = 0.2;
    double alpha_delta_ = 0.2;
    double filtered_v_ = 0.0;
    double filtered_a_ = 0.0;
    double filtered_yaw_ = 0.0;
    double filtered_delta_ = 0.0;
    // ---
    bool initialized_;
    double last_v_;                   // 上一帧纵向速度 (用于差分计算加速度)
    ros::Time last_time_;             // 上一帧时间戳
};

} // namespace planning
