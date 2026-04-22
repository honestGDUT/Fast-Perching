#include "planning/ackermann_parser.h"
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <cmath>

namespace planning {

AckermannParser::AckermannParser(double wheelbase) 
    : wheelbase_(wheelbase), initialized_(false), last_v_(0.0) {}

void AckermannParser::setWheelbase(double wheelbase) {
    wheelbase_ = wheelbase;
    current_state_.L = wheelbase;
}

void AckermannParser::processOdom(const nav_msgs::OdometryConstPtr& msg) {
    // 1. 解析三维质心位置 (Position)
    current_state_.pos.x() = msg->pose.pose.position.x;
    current_state_.pos.y() = msg->pose.pose.position.y;
    current_state_.pos.z() = msg->pose.pose.position.z;

    // 2. 解析航向角 (Yaw)
    // 仿真器输出的是包含偏航的四元数，这里转为 Euler 角
    tf2::Quaternion q(
        msg->pose.pose.orientation.x,
        msg->pose.pose.orientation.y,
        msg->pose.pose.orientation.z,
        msg->pose.pose.orientation.w
    );
    tf2::Matrix3x3 m(q);
    double roll, pitch, yaw;
    m.getRPY(roll, pitch, yaw);
    current_state_.yaw = yaw;

    // 3. 提取纵向基准速度 (Velocity)
    double current_v = msg->twist.twist.linear.x;
    current_state_.v = current_v;

    // 4. 逆解物理前轮转向角 (Steering Delta)
    // 根据阿克曼后轴质心运动学: omega = (v / L) * tan(delta)
    // 反推: delta = atan2(omega * L, v)
    double angular_z = msg->twist.twist.angular.z;
    if (std::abs(current_v) < 1e-3) {
        // v 过小或者静止时，为避免除 0 不稳定且转向无意义，清零
        current_state_.delta = 0.0;
    } else {
        current_state_.delta = std::atan2(angular_z * wheelbase_, current_v);
    }

    // 5. 差分计算纵向加速度 (Acceleration)
    ros::Time current_time = msg->header.stamp;
    if (!initialized_) {
        current_state_.a = 0.0;
        initialized_ = true;
    } else {
        double dt = (current_time - last_time_).toSec();
        if (dt > 0.0 && dt < 1.0) {  // 加入 dt 限定保护，防止 ROS 时钟跳跃导致奇异的冲击
            current_state_.a = (current_v - last_v_) / dt;
        } else {
            current_state_.a = 0.0;
        }
    }

    // 赋值并保存上下文用于下次差分
    current_state_.L = wheelbase_;
    last_v_ = current_v;
    last_time_ = current_time;
}

AckermannState AckermannParser::getAckermannState() const {
    return current_state_;
}

} // namespace planning
