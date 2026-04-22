#pragma once

#include <ros/ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Twist.h>
#include <nav_msgs/Odometry.h>
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Geometry>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_eigen/tf2_eigen.h>
#include "planning/ackermann_parser.h"

namespace planning {

class TargetEstimator {
 public:
  TargetEstimator(ros::NodeHandle& nh) : nh_(nh) {
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(tf_buffer_);

    int uav_id = 1;
    nh_.param("uav_id", uav_id, 1);
    std::string detection_topic = "/uav" + std::to_string(uav_id) + "/object_detection/landpad_det_map";                                                                      
    aruco_sub_ = nh_.subscribe<geometry_msgs::PoseStamped>(
        detection_topic, 10, &TargetEstimator::arucoCallback, this, ros::TransportHints().tcpNoDelay());                                                                          
        
    std::string target_odom_topic;
    nh_.param<std::string>("target_odom_topic", target_odom_topic, "/ugv_0/odom");
    std::string target_vel_topic;
    nh_.param<std::string>("target_vel_topic", target_vel_topic, "/ugv_0/vel");

    target_odom_sub_ = nh_.subscribe<nav_msgs::Odometry>(
        target_odom_topic, 10, &TargetEstimator::odomCallback, this, ros::TransportHints().tcpNoDelay());                                                        
    target_vel_sub_ = nh_.subscribe<geometry_msgs::Twist>(
        target_vel_topic, 10, &TargetEstimator::velCallback, this, ros::TransportHints().tcpNoDelay());                                                                           
    ROS_WARN("[TargetEstimator] Subscribing to %s and %s", target_odom_topic.c_str(), target_vel_topic.c_str());                                                                             
    ekf_debug_pub_ = nh_.advertise<nav_msgs::Odometry>("/target_ekf_odom", 10);
    corrected_odom_pub_ = nh_.advertise<nav_msgs::Odometry>("/drone0/planning/target_odom_corrected", 10);
    debug_timer_ = nh_.createTimer(ros::Duration(0.05), &TargetEstimator::debugCallback, this);

    // EKF Initialization
    initEKF();
    
    gps_p_.setZero();
    gps_v_.setZero();
    offset_p_.setZero();

    nh_.param("ugv_z_offset", ugv_z_offset_, 1.97); // 默认1.97，建议launch中覆盖
    nh_.param("ugv_x_offset", ugv_x_offset_, 0.0);  // 默认0.0，建议launch中覆盖
  }

  // Get current estimated state propagated to 'now'
  bool getTargetState(Eigen::Vector3d& p, Eigen::Vector3d& v) {
    if (!initialized_) return false;
    
    ros::Time now = ros::Time::now();
    double dt = (now - last_update_time_).toSec();
    
    // Simple state extrapolation for high-freq control queries
    // x_k = x_{k-1} + v_{k-1} * dt
    if (dt > 0) {
        Eigen::VectorXd x_pred = x_;
        x_pred.head(3) += x_.tail(3) * dt;
        p = x_pred.head(3);
        v = x_pred.tail(3);
    } else {
        p = x_.head(3);
        v = x_.tail(3);
    }
    return true;
  }

  // 获取带完整阿克曼运动学的数据供预测和多项式规划使用
  bool getAckermannState(AckermannState& state) {
    if (!initialized_ || !ack_parser_.isInitialized()) return false;
    // 原汁原味抛出包含 yaw delta a 的原始仿真物理状态
    state = ack_parser_.getAckermannState();
    
    // (可选)这里也可以拿上面 EKF 修正后的位置 state.pos = x_.head(3); 来覆盖里程计自身漂移
    // 目前保持原味里程计
    return true;
  }

 private:
  ros::NodeHandle nh_;
  AckermannParser ack_parser_; // 内置 parser
  ros::Subscriber aruco_sub_;
  ros::Subscriber target_odom_sub_;
  ros::Subscriber target_vel_sub_;
  ros::Publisher ekf_debug_pub_;
  ros::Publisher corrected_odom_pub_;
  ros::Timer debug_timer_;
  
  tf2_ros::Buffer tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  // EKF State
  // x: [px, py, pz, vx, vy, vz]
  Eigen::VectorXd x_; 
  Eigen::MatrixXd P_; // Covariance
  Eigen::MatrixXd Q_; // Process Noise
  Eigen::MatrixXd R_vis_; // Vision Measurement Noise
  Eigen::MatrixXd R_gps_; // GPS Measurement Noise (Pos + Vel)

  bool initialized_ = false;
  ros::Time last_update_time_;
  ros::Time last_vision_time_;

  // GPS Handling
  Eigen::Vector3d gps_p_, gps_v_;
  Eigen::Vector3d offset_p_; // Vision - GPS offset
  Eigen::Quaterniond last_odom_q_ = Eigen::Quaterniond::Identity();
  bool has_gps_ = false;

  double ugv_z_offset_ = 1.97;
  double ugv_x_offset_ = 0.0;

  void initEKF() {
      x_ = Eigen::VectorXd::Zero(6);
      P_ = Eigen::MatrixXd::Identity(6, 6);
      
      // Initialize Covariance
      P_.topLeftCorner(3, 3) *= 0.1;
      P_.bottomRightCorner(3, 3) *= 1.0;

      // Process Noise (Q)
      Q_ = Eigen::MatrixXd::Identity(6, 6);
      Q_.topLeftCorner(3, 3) *= 0.001; // Position process noise
      Q_.bottomRightCorner(3, 3) *= 0.01; // Velocity process noise

      // Measurement Noise (R)
      // Vision is trusted more for Position
      R_vis_ = Eigen::MatrixXd::Identity(3, 3) * 0.01; 
      
      // GPS is trusted less for Position (due to offset drift), but used for Velocity
      R_gps_ = Eigen::MatrixXd::Identity(6, 6);
      R_gps_.topLeftCorner(3, 3) *= 0.1; 
      R_gps_.bottomRightCorner(3, 3) *= 0.05; // GPS Velocity is usually good
  }

  void predictEKF(double dt) {
      if (dt <= 0) return;

      // F Matrix: Constant Velocity Model
      // [ I  I*dt ]
      // [ 0   I   ]
      Eigen::MatrixXd F = Eigen::MatrixXd::Identity(6, 6);
      F.topRightCorner(3, 3) = Eigen::MatrixXd::Identity(3, 3) * dt;

      // Predict State
      x_ = F * x_;

      // Predict Covariance: P = F*P*F' + Q
      // Scale Q by dt to account for time integration ? 
      // Simplified: Q is per step or scaled. Let's scale Q by dt roughly.
      Eigen::MatrixXd Q_scaled = Q_ * dt;
      P_ = F * P_ * F.transpose() + Q_scaled;
  }

  void updateEKF_Vision(const Eigen::Vector3d& z_pos) {
      // H Matrix: Measure Position only
      // [ I  0 ]
      Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 6);
      H.topLeftCorner(3, 3) = Eigen::MatrixXd::Identity(3, 3);

      Eigen::VectorXd z(3);
      z << z_pos(0), z_pos(1), z_pos(2);

      Eigen::VectorXd y = z - H * x_; // Innovation
      Eigen::MatrixXd S = H * P_ * H.transpose() + R_vis_; // Innovation Covariance
      Eigen::MatrixXd K = P_ * H.transpose() * S.inverse(); // Kalman Gain

      x_ = x_ + K * y;
      Eigen::MatrixXd I = Eigen::MatrixXd::Identity(6, 6);
      P_ = (I - K * H) * P_;
  }

  void updateEKF_GPS(const Eigen::Vector3d& z_pos, const Eigen::Vector3d& z_vel) {
      // H Matrix: Measure Position and Velocity
      // [ I  0 ]
      // [ 0  I ]
      Eigen::MatrixXd H = Eigen::MatrixXd::Identity(6, 6);

      Eigen::VectorXd z(6);
      z << z_pos(0), z_pos(1), z_pos(2), z_vel(0), z_vel(1), z_vel(2);

      Eigen::VectorXd y = z - H * x_;
      Eigen::MatrixXd S = H * P_ * H.transpose() + R_gps_;
      Eigen::MatrixXd K = P_ * H.transpose() * S.inverse();

      x_ = x_ + K * y;
      Eigen::MatrixXd I = Eigen::MatrixXd::Identity(6, 6);
      P_ = (I - K * H) * P_;
  }

  void velCallback(const geometry_msgs::TwistConstPtr& msg) {
    Eigen::Vector3d v(msg->linear.x, msg->linear.y, msg->linear.z);
    
    // Check frame_id to decide if rotation is needed
    // if (msg->header.frame_id.find("world") != std::string::npos || 
    //    msg->header.frame_id.find("map") != std::string::npos) {
    //    gps_v_ = v;
    // } else {
        // Assume Body Frame: Rotate by Body Attitude using Odom Quaternion
        gps_v_ = last_odom_q_ * v;      
    // }
  }
  
  void odomCallback(const nav_msgs::OdometryConstPtr& msg) {
    ROS_INFO_ONCE("[TargetEstimator] Entered odomCallback! Msg frame: %s", msg->header.frame_id.c_str());
    

    
    // Publish corrected odom (original x - 0.6)
    nav_msgs::Odometry corrected_msg = *msg;
    corrected_msg.pose.pose.position.x -= 0.6;
    corrected_odom_pub_.publish(corrected_msg);

    // GPS/Odom Raw Data
    // NOTE: Preserving user's X offset manual fix
    double yaw = 0.0;
    const auto& q_msg = msg->pose.pose.orientation;
    double qw = q_msg.w, qx = q_msg.x, qy = q_msg.y, qz = q_msg.z;
    // 四元数转欧拉角
    double siny_cosp = 2.0 * (qw * qz + qx * qy);
    double cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
    yaw = std::atan2(siny_cosp, cosy_cosp);
    // 应用x轴和z轴偏移
    double px = msg->pose.pose.position.x + ugv_x_offset_ * std::cos(yaw);
    double py = msg->pose.pose.position.y + ugv_x_offset_ * std::sin(yaw);
    double pz = msg->pose.pose.position.z + ugv_z_offset_;
    Eigen::Vector3d raw_p(px, py, pz);
    // Extract valid states from python sim via parser
    nav_msgs::OdometryPtr ackermann_corrected_msg(new nav_msgs::Odometry(*msg));
    ackermann_corrected_msg->pose.pose.position.x += ugv_x_offset_ * std::cos(yaw);
    ackermann_corrected_msg->pose.pose.position.y += ugv_x_offset_ * std::sin(yaw);
    ackermann_corrected_msg->pose.pose.position.z += ugv_z_offset_;
    ack_parser_.processOdom(ackermann_corrected_msg);

    Eigen::Vector3d raw_v_body(msg->twist.twist.linear.x, msg->twist.twist.linear.y, msg->twist.twist.linear.z);
    Eigen::Quaterniond q(qw, qx, qy, qz);
    // Eigen::Vector3d raw_v_world = q * raw_v_body;

    gps_p_ = raw_p;
    // gps_v_ = raw_v_world;
    last_odom_q_ = q;
    has_gps_ = true;

    if (!initialized_) {
      x_.head(3) = gps_p_;
      x_.tail(3) = gps_v_;
      last_update_time_ = msg->header.stamp;
      last_vision_time_ = msg->header.stamp; // Prevent immediate timeout
      initialized_ = true;
      ROS_INFO("[TargetEstimator] Initialized with GPS.");
      return;
    }

    // Prediction Step
    double dt = (msg->header.stamp - last_update_time_).toSec();
    // Sanity check dt
    if(dt < 0) dt = 0; if (dt > 1.0) dt = 0.1;
    predictEKF(dt);
    last_update_time_ = msg->header.stamp;

    // FUSION LOGIC:
    // If Vision is active, we trust Vision for Position. 
    // We update the Offset = Vision_Est - GPS_Raw
    // We can still use GPS Velocity to update EKF.
    
    double time_since_vision = (msg->header.stamp - last_vision_time_).toSec();
    bool vision_is_good = (time_since_vision < 0.5);

    if (vision_is_good) {
        // Calculate/Smooth Offset
        // offset = x_est_pos - gps_raw
        Eigen::Vector3d current_offset = x_.head(3) - gps_p_;
        if (offset_p_.norm() < 1e-3) {
            offset_p_ = current_offset;
        } else {
            offset_p_ = 0.05 * current_offset + 0.95 * offset_p_; // Low pass filter
        }
        
        // Update EKF with GPS Velocity ONLY (Optional: helps if vision vel is noisy)
        // Here we can treat GPS as full update but with HIGH noise for position?
        // Let's just update Velocity from GPS? 
        // Or simpler: If vision is good, don't update EKF with GPS position, to avoid fighting. 
        // Just update Velocity is safer.
        
        // Let's construct a Velocity Only update for this case
        // H = [0, I]
        Eigen::MatrixXd H_vel = Eigen::MatrixXd::Zero(3, 6);
        H_vel.bottomRightCorner(3, 3) = Eigen::MatrixXd::Identity(3,3);
        Eigen::VectorXd z_vel(3); 
        z_vel << gps_v_(0), gps_v_(1), gps_v_(2);
        
        // Temp vars for update
        Eigen::VectorXd y = z_vel - H_vel * x_;
        Eigen::MatrixXd S = H_vel * P_ * H_vel.transpose() + R_gps_.bottomRightCorner(3,3);
        Eigen::MatrixXd K = P_ * H_vel.transpose() * S.inverse();
        
        x_ = x_ + K * y;
        P_ = (Eigen::MatrixXd::Identity(6,6) - K * H_vel) * P_;

    } else {
        // Vision Lost -> Use GPS Position + Offset
        Eigen::Vector3d corrected_gps_pos = gps_p_ + offset_p_;
        ROS_INFO_ONCE("offset_p_: [%.3f, %.3f, %.3f]", offset_p_(0), offset_p_(1), offset_p_(2));
        updateEKF_GPS(corrected_gps_pos, gps_v_);
    }
  }

  void arucoCallback(const geometry_msgs::PoseStampedConstPtr& msg) {
    Eigen::Vector3d curr_p;
    
    if (msg->header.frame_id == "map" || msg->header.frame_id == "world") {
        curr_p = Eigen::Vector3d(msg->pose.position.x, 
                                 msg->pose.position.y, 
                                 msg->pose.position.z);
    } else {
        geometry_msgs::PoseStamped pose_in_world;
        try {
          geometry_msgs::TransformStamped transform = 
              tf_buffer_.lookupTransform("map", msg->header.frame_id, ros::Time(0));
          tf2::doTransform(*msg, pose_in_world, transform);
          curr_p = Eigen::Vector3d(pose_in_world.pose.position.x,
                                   pose_in_world.pose.position.y,
                                   pose_in_world.pose.position.z);
        } catch (tf2::TransformException &ex) {
          ROS_WARN_THROTTLE(1.0, "[TargetEstimator] TF Lookup Failed: %s", ex.what());
          return;
        }
    }

    if (!initialized_) {
      x_.head(3) = curr_p;
      x_.tail(3).setZero();
      last_update_time_ = msg->header.stamp;
      last_vision_time_ = msg->header.stamp;
      initialized_ = true;
      return;
    }

    double dt = (msg->header.stamp - last_update_time_).toSec();
    if(dt < 0) dt = 0; if (dt > 1.0) dt = 0.1;

    predictEKF(dt);
    last_update_time_ = msg->header.stamp;
    last_vision_time_ = msg->header.stamp; // Update vision time

    updateEKF_Vision(curr_p);
    ROS_WARN_ONCE("[TargetEstimator] Vision Update: P=%.2f %.2f %.2f", curr_p(0), curr_p(1), curr_p(2));
  }

  void debugCallback(const ros::TimerEvent& e) {
      if (!initialized_) return;
      
      nav_msgs::Odometry msg;
      msg.header.stamp = ros::Time::now();
      msg.header.frame_id = "map"; 
      
      // Publish current EKF state
      msg.pose.pose.position.x = x_(0);
      msg.pose.pose.position.y = x_(1);
      msg.pose.pose.position.z = x_(2);
      msg.twist.twist.linear.x = x_(3);
      msg.twist.twist.linear.y = x_(4);
      msg.twist.twist.linear.z = x_(5);
      
      ekf_debug_pub_.publish(msg);
  }
};

} // namespace planning
