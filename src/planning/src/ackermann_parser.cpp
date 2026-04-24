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
    tf2::Quaternion q(
        msg->pose.pose.orientation.x,
        msg->pose.pose.orientation.y,
        msg->pose.pose.orientation.z,
        msg->pose.pose.orientation.w
    );
    tf2::Matrix3x3 m(q);
    double roll, pitch, yaw;
    m.getRPY(roll, pitch, yaw);

    // 3. 提取纵向基准速度 (Velocity)
    double current_v = msg->twist.twist.linear.x;

    // 4. 逆解物理前轮转向角 (Steering Delta)
    double angular_z = msg->twist.twist.angular.z;
    double current_delta = 0.0;
    if (std::abs(current_v) < 1e-3) {
        current_delta = 0.0;
    } else {
        current_delta = std::atan2(angular_z * wheelbase_, current_v);
    }

    // 5. 差分计算纵向加速度 (Acceleration)
    ros::Time current_time = msg->header.stamp;
    double current_a = 0.0;
    if (!initialized_) {
        current_a = 0.0;
        filtered_v_ = current_v;
        filtered_a_ = current_a;
        filtered_yaw_ = yaw;
        filtered_delta_ = current_delta;
        initialized_ = true;
    } else {
        double dt = (current_time - last_time_).toSec();
        if (dt > 0.0 && dt < 1.0) {
            current_a = (current_v - last_v_) / dt;
        } else {
            current_a = 0.0;
        }
        // 一阶低通滤波
        filtered_v_ = alpha_v_ * current_v + (1.0 - alpha_v_) * filtered_v_;
        filtered_a_ = alpha_a_ * current_a + (1.0 - alpha_a_) * filtered_a_;
        // yaw角度滤波需考虑周期性
        double dyaw = yaw - filtered_yaw_;
        if (dyaw > M_PI) dyaw -= 2 * M_PI;
        if (dyaw < -M_PI) dyaw += 2 * M_PI;
        filtered_yaw_ += alpha_yaw_ * dyaw;
        if (filtered_yaw_ > M_PI) filtered_yaw_ -= 2 * M_PI;
        if (filtered_yaw_ < -M_PI) filtered_yaw_ += 2 * M_PI;
        filtered_delta_ = alpha_delta_ * current_delta + (1.0 - alpha_delta_) * filtered_delta_;
    }

    // 更新状态
    current_state_.yaw = filtered_yaw_;
    current_state_.v = filtered_v_;
    current_state_.a = filtered_a_;
    current_state_.delta = filtered_delta_;
    current_state_.L = wheelbase_;
    last_v_ = current_v;
    last_time_ = current_time;
}

AckermannState AckermannParser::getAckermannState() const {
    return current_state_;
}

} // namespace planning
