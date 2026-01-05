#pragma once
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Geometry>
#include <ros/ros.h>
#include <nav_msgs/Odometry.h>

namespace planning {

class TargetEstimator {
 public:
  TargetEstimator() {}
  ~TargetEstimator() {}

  void update(const nav_msgs::OdometryConstPtr& msg) {
    pos_ << msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z;
    vel_ << msg->twist.twist.linear.x, msg->twist.twist.linear.y, msg->twist.twist.linear.z;
    Eigen::Quaterniond q(msg->pose.pose.orientation.w,
                         msg->pose.pose.orientation.x,
                         msg->pose.pose.orientation.y,
                         msg->pose.pose.orientation.z);
    // Assuming heading is yaw
    // heading_ = ...
  }

  Eigen::Vector3d getPosition() const { return pos_; }
  Eigen::Vector3d getVelocity() const { return vel_; }

 private:
  Eigen::Vector3d pos_{0, 0, 0};
  Eigen::Vector3d vel_{0, 0, 0};
};

} // namespace planning
