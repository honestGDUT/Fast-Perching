#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <nodelet/nodelet.h>
#include <ros/package.h>
#include <ros/ros.h>
#include <std_msgs/Empty.h>
#include <quadrotor_msgs/PolynomialTrajectory.h>
#include <traj_opt/traj_opt.h>
#include <planning/target_estimator.hpp>

#include <eigen3/Eigen/Core>
#include <atomic>
#include <dynamic_reconfigure/server.h>
#include <thread>
#include <vis_utils/vis_utils.hpp>

#include <planning/PlanningTuningConfig.h>

namespace planning {

Eigen::IOFormat CommaInitFmt(Eigen::StreamPrecision, Eigen::DontAlignCols, ", ", ", ", "", "", " << ", ";");

class Nodelet : public nodelet::Nodelet {
 private:
  std::thread initThread_;
  ros::Subscriber triger_sub_;
  ros::Timer plan_timer_;

  std::shared_ptr<vis_utils::VisUtils> visPtr_;
  std::shared_ptr<traj_opt::TrajOpt> trajOptPtr_;
  std::shared_ptr<TargetEstimator> targetEstimatorPtr_;

  // dynamic reconfigure
  using DynCfg = planning::PlanningTuningConfig;
  using DynServer = dynamic_reconfigure::Server<DynCfg>;
  std::shared_ptr<DynServer> dyn_server_;

  // NOTE planning or fake target
  bool target_ = false;
  Eigen::Vector3d goal_;

  // NOTE just for debug
  bool debug_ = false;
  bool once_ = false;
  bool debug_replan_ = false;

  double tracking_dur_, tracking_dist_, tolerance_d_;
  Eigen::Vector3d perching_p_, perching_v_, perching_axis_;
  double perching_theta_;
  
  // Initial state for replanning debug
  Eigen::Vector3d init_p_;

  Trajectory traj_poly_;
  ros::Time replan_stamp_;
  int traj_id_ = 0;
  bool wait_hover_ = true;
  bool force_hover_ = true;

  int plan_hz_ = 20;

  // Add real-time target tracking vars
  bool active_tracking_ = false;
  double last_callback_time_ = -1.0;
  int curve_type_ = 0;
  double curve_speed_ = 1.0;
  double curve_omega_ = 0.5;
  double curve_radius_ = 1.0;
  double target_yaw_ = 0.0;
  Eigen::Vector3d current_target_p_;
  Eigen::Vector3d current_target_v_;
  
  // Comm limit simulation
  double target_update_hz_ = 2.0; // 2Hz message receive rate
  double last_target_recv_time_ = -1.0;
  Eigen::Vector3d received_target_p_;
  Eigen::Vector3d received_target_v_;
  double received_target_yaw_ = 0.0;

  std::atomic_bool triger_received_ = ATOMIC_VAR_INIT(false);

  // Position command publishing (similar to traj_server)
  ros::Publisher traj_pub_;
  ros::Subscriber odom_sub_;
  Eigen::Vector3d odom_p_;
  bool has_odom_ = false;

  void odom_callback(const nav_msgs::OdometryConstPtr& msg) {
    odom_p_(0) = msg->pose.pose.position.x;
    odom_p_(1) = msg->pose.pose.position.y;
    odom_p_(2) = msg->pose.pose.position.z;
    ROS_INFO_ONCE("Odom received in planning nodelet.");
    has_odom_ = true;
  }

 quadrotor_msgs::PolynomialTrajectory traj2msg(Trajectory traj){
    static int count=0;
    quadrotor_msgs::PolynomialTrajectory traj_msg;
    traj_msg.header.seq = count;
    traj_msg.header.stamp = ros::Time::now();
    //traj_msg.header.frame_id = config.odomFrame;
    traj_msg.trajectory_id = count;
    traj_msg.action = quadrotor_msgs::PolynomialTrajectory::ACTION_ADD;
    traj_msg.num_order = traj[0].getOrder(); // the order of polynomial
    traj_msg.num_segment = traj.getPieceNum();
    traj_msg.start_yaw = 0;
    traj_msg.final_yaw = 0;
    for(unsigned int i=0; i<traj_msg.num_segment; i++)
    {
        for (unsigned int j = 0; j <= traj[i].getOrder(); j++)
        {
          CoefficientMat coemat = traj[i].normalizePosCoeffMat();
          traj_msg.coef_x.push_back(coemat(0,j));
          traj_msg.coef_y.push_back(coemat(1,j));
          traj_msg.coef_z.push_back(coemat(2,j));
        }
        traj_msg.time.push_back(traj[i].getDuration());
        traj_msg.order.push_back(traj[i].getOrder());
    }
    traj_msg.mag_coeff = 1;
    count++;
    return traj_msg;
  }

  void triger_callback(const geometry_msgs::PoseStampedConstPtr& msgPtr) {
    goal_ << msgPtr->pose.position.x, msgPtr->pose.position.y, 1.0;
    triger_received_ = true;
    active_tracking_ = true;
    last_callback_time_ = -1.0;
    current_target_p_ = perching_p_;
    current_target_v_ = perching_v_;
    if (current_target_v_.norm() > 0.01) {
        target_yaw_ = atan2(current_target_v_.y(), current_target_v_.x());
    } else {
        target_yaw_ = 0.0;
    }
    received_target_p_ = current_target_p_;
    received_target_v_ = current_target_v_;
    received_target_yaw_ = target_yaw_;
    last_target_recv_time_ = ros::Time::now().toSec();
  }

  void debug_timer_callback(const ros::TimerEvent& event) {
    if (!active_tracking_) {
      return;
    }

    double now = ros::Time::now().toSec();
    double dt = 0.0;
    if (last_callback_time_ < 0) {
      dt = 1.0 / plan_hz_;
    } else {
      dt = now - last_callback_time_;
    }
    last_callback_time_ = now;

    // Update "Real" Target State (Truth in Simulation at 20Hz)
    switch (curve_type_) {
      case 0: // straight
        current_target_p_ = current_target_p_ + current_target_v_ * dt;
        break;
      case 1: { // circle (constant yaw rate)
        double speed = curve_speed_;
        target_yaw_ += curve_omega_ * dt;
        current_target_v_.x() = speed * cos(target_yaw_);
        current_target_v_.y() = speed * sin(target_yaw_);
        current_target_v_.z() = 0;
        current_target_p_ = current_target_p_ + current_target_v_ * dt;
        break;
      }
      case 2: { // sine lateral oscillation
        double speed = curve_speed_;
        double lateral = curve_radius_ * curve_omega_ * cos(now * curve_omega_);
        current_target_v_.x() = speed;
        current_target_v_.y() = lateral;
        current_target_v_.z() = 0;
        current_target_p_ = current_target_p_ + current_target_v_ * dt;
        if (current_target_v_.norm() > 0.01) {
            target_yaw_ = atan2(current_target_v_.y(), current_target_v_.x());
        }
        break;
      }
      default:
        current_target_p_ = current_target_p_ + current_target_v_ * dt;
    }

    // --- Communication Limit Simulation ---
    // Update drone's "received" knowledge only at target_update_hz_
    if (now - last_target_recv_time_ >= 1.0 / target_update_hz_) {
        received_target_p_ = current_target_p_;
        received_target_v_ = current_target_v_;
        received_target_yaw_ = target_yaw_;
        last_target_recv_time_ = now;
    } else {
        // Blind window: Drone linearly extrapolates the last received state
        // It doesn't know about angular/curve changes since the last message!
        received_target_p_ = received_target_p_ + received_target_v_ * dt;
    }

    // The trajectories are planned using what the drone current knows (received state)
    Eigen::Vector3d target_p = received_target_p_;
    Eigen::Vector3d target_v = received_target_v_;
    double plan_yaw = received_target_yaw_;

    // Generate Initial State
    Eigen::MatrixXd iniState;
    iniState.setZero(3, 4);
    
    // In actual flight we use odom_p_, in debug we use the previously planned trajectory state a bit into the future
    if (has_odom_ && !debug_) {
      iniState.col(0) = odom_p_; 
      // Simplified: fallback vel/acc from last traj 
      if (traj_poly_.getTotalDuration() > 0) {
        iniState.col(1) = traj_poly_.getVel(0.0);
        iniState.col(2) = traj_poly_.getAcc(0.0);
        iniState.col(3) = traj_poly_.getJer(0.0);
      }
    } else {
      if (traj_poly_.getTotalDuration() > dt) {
        iniState.col(0) = traj_poly_.getPos(dt);
        iniState.col(1) = traj_poly_.getVel(dt);
        iniState.col(2) = traj_poly_.getAcc(dt);
        iniState.col(3) = traj_poly_.getJer(dt);
      } else {
        iniState.col(0) = init_p_;
        iniState.col(1) = perching_v_;
      }
    }

    // Dynamic Land Q calculation (rotate land gear with the moving target)
    Eigen::Quaterniond target_q;
    Eigen::AngleAxisd Rz(plan_yaw, Eigen::Vector3d::UnitZ());
    target_q = Eigen::Quaterniond(Rz);

    Eigen::Quaterniond land_q(1, 0, 0, 0);
    Eigen::Vector3d axis = perching_axis_.normalized();
    double theta = perching_theta_ * 0.5;
    land_q.w() = cos(theta);
    land_q.x() = axis.x() * sin(theta);
    land_q.y() = axis.y() * sin(theta);
    land_q.z() = axis.z() * sin(theta);
    land_q = target_q * land_q;

    // generate trajectory
    Trajectory traj;
    bool generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_p, target_v, land_q, 10, traj);
    if (generate_new_traj_success) {
      traj_poly_ = traj; // update global latest traj
      visPtr_->visualize_traj(traj, "traj");

      Eigen::Vector3d tail_pos = traj.getPos(traj.getTotalDuration());
      Eigen::Vector3d tail_vel = traj.getVel(traj.getTotalDuration());
      visPtr_->visualize_arrow(tail_pos, tail_pos + 0.5 * tail_vel, "tail_vel");

      if (traj_pub_) {
        quadrotor_msgs::PolynomialTrajectory traj_msg;
        traj_msg = traj2msg(traj);
        traj_pub_.publish(traj_msg);
      }
    } else {
      // ROS_WARN("generate_traj failed at replan step");
    }

    // Publish target odom for visualization
    nav_msgs::Odometry msg;
    msg.header.frame_id = "world";
    msg.pose.pose.position.x = target_p.x();
    msg.pose.pose.position.y = target_p.y();
    msg.pose.pose.position.z = target_p.z();
    msg.pose.pose.orientation.w = land_q.w();
    msg.pose.pose.orientation.x = land_q.x();
    msg.pose.pose.orientation.y = land_q.y();
    msg.pose.pose.orientation.z = land_q.z();
    msg.header.stamp = ros::Time::now();
    visPtr_->pub_msg(msg, "target_odom_received");

    // Also publish the real target to see the difference in rviz
    nav_msgs::Odometry msg_real = msg;
    msg_real.pose.pose.position.x = current_target_p_.x();
    msg_real.pose.pose.position.y = current_target_p_.y();
    msg_real.pose.pose.position.z = current_target_p_.z();
    Eigen::Quaterniond q_real;
    Eigen::AngleAxisd Rz_real(target_yaw_, Eigen::Vector3d::UnitZ());
    Eigen::Quaterniond land_q_real(1, 0, 0, 0);
    land_q_real.w() = cos(theta);
    land_q_real.x() = axis.x() * sin(theta);
    land_q_real.y() = axis.y() * sin(theta);
    land_q_real.z() = axis.z() * sin(theta);
    land_q_real = Eigen::Quaterniond(Rz_real) * land_q_real;
    msg_real.pose.pose.orientation.w = land_q_real.w();
    msg_real.pose.pose.orientation.x = land_q_real.x();
    msg_real.pose.pose.orientation.y = land_q_real.y();
    msg_real.pose.pose.orientation.z = land_q_real.z();
    visPtr_->pub_msg(msg_real, "target_odom"); // Original topic is truth

    // === Drone State Sim Visualization & Status Check ===
    Eigen::Vector3d p = has_odom_ ? odom_p_ : init_p_;
    Eigen::Vector3d v = Eigen::Vector3d::Zero();
    Eigen::Vector3d a = Eigen::Vector3d::Zero();
    Eigen::Vector3d j = Eigen::Vector3d::Zero();

    if (traj_poly_.getTotalDuration() > 0) {
      if (traj_poly_.getTotalDuration() > dt) {
        p = has_odom_ ? odom_p_ : traj_poly_.getPos(dt);
        v = traj_poly_.getVel(dt);
        a = traj_poly_.getAcc(dt);
        j = traj_poly_.getJer(dt);
      } else {
        p = has_odom_ ? odom_p_ : traj_poly_.getPos(traj_poly_.getTotalDuration());
        v = traj_poly_.getVel(traj_poly_.getTotalDuration());
        a = traj_poly_.getAcc(traj_poly_.getTotalDuration());
        j = traj_poly_.getJer(traj_poly_.getTotalDuration());
      }
    }
    
    // Sim visualization
    if (!has_odom_ && traj_poly_.getTotalDuration() > 0) {
      Eigen::Vector3d g(0, 0, -9.8);
      Eigen::Vector3d thrust = a - g;
      
      auto v2q = [](const Eigen::Vector3d& vec, Eigen::Quaterniond& q) -> bool {
        double a_v = vec.x(); double b_v = vec.y(); double c_v = vec.z();
        if (c_v == -1) return false;
        double d_v = 1.0 / sqrt(2.0 * (1 + c_v));
        q.w() = (1 + c_v) * d_v; q.x() = -b_v * d_v; q.y() = a_v * d_v; q.z() = 0;
        return true;
      };

      Eigen::Quaterniond q;
      if(v2q(thrust.normalized(), q)) {
         msg.pose.pose.position.x = p.x(); msg.pose.pose.position.y = p.y(); msg.pose.pose.position.z = p.z();
         msg.pose.pose.orientation.w = q.w(); msg.pose.pose.orientation.x = q.x(); msg.pose.pose.orientation.y = q.y(); msg.pose.pose.orientation.z = q.z();
         msg.header.stamp = ros::Time::now();
         visPtr_->pub_msg(msg, "odom");
      }
    }

    // 1) Collision Check
    if (active_tracking_ && traj_poly_.getTotalDuration() > 0 && trajOptPtr_->check_collilsion(p, a, current_target_p_)) {
      ROS_WARN_THROTTLE(0.5, "Collide! dist to target: %f", (p - target_p).norm());
    }

    // 2) Landing Verification 
    if (active_tracking_) {
      double dz = std::abs(p.z() - current_target_p_.z());
      double dxy = (p.head<2>() - current_target_p_.head<2>()).norm();
      if (dz < 0.15 && dxy < 0.3) {
        ROS_INFO_STREAM("[1;32mPerching Successful! Error: dxy=" << dxy << "m, dz=" << dz << "m[0m");
        std::cout << "Final Position: " << p.transpose() << " \nFinal tailV: " << v.transpose() << std::endl;
        
        std::cout << "max thrust: " << traj_poly_.getMaxThrust() << std::endl;
        std::cout << "max Vel: " << traj_poly_.getMaxVelRate() << std::endl;
        std::cout << "max Acc: " << traj_poly_.getMaxAccRate() << std::endl;
        
        active_tracking_ = false; // Stop tracking successfully
      }
    }
  }

  void init(ros::NodeHandle& nh) {
    // set parameters of planning
    nh.getParam("replan", debug_replan_);

    // Curve tracking configs
    nh.param("curve_type", curve_type_, 1);
    nh.param("curve_speed", curve_speed_, 1.0);
    nh.param("curve_omega", curve_omega_, 0.5);
    nh.param("curve_radius", curve_radius_, 1.0);

    // Comm limits
    nh.param("target_update_hz", target_update_hz_, 2.0);

    // NOTE once
    nh.getParam("perching_px", perching_p_.x());
    nh.getParam("perching_py", perching_p_.y());
    nh.getParam("perching_pz", perching_p_.z());
    nh.getParam("perching_vx", perching_v_.x());
    nh.getParam("perching_vy", perching_v_.y());
    nh.getParam("perching_vz", perching_v_.z());
    nh.getParam("perching_axis_x", perching_axis_.x());
    nh.getParam("perching_axis_y", perching_axis_.y());
    nh.getParam("perching_axis_z", perching_axis_.z());
    nh.getParam("perching_theta", perching_theta_);
    
    // Initial State defaults
    nh.param("init_x", init_p_.x(), 0.0);
    nh.param("init_y", init_p_.y(), 0.0);
    nh.param("init_z", init_p_.z(), 3.0);

    visPtr_ = std::make_shared<vis_utils::VisUtils>(nh);
    trajOptPtr_ = std::make_shared<traj_opt::TrajOpt>(nh);
    targetEstimatorPtr_ = std::make_shared<TargetEstimator>(nh);

    // dynamic reconfigure (runtime tuning)
    dyn_server_ = std::make_shared<DynServer>(nh);
    typename DynServer::CallbackType cb = [this, nh](DynCfg& config, uint32_t /*level*/) mutable {
      // Perching target
      perching_p_.x() = config.perching_px;
      perching_p_.y() = config.perching_py;
      perching_p_.z() = config.perching_pz;
      perching_v_.x() = config.perching_vx;
      perching_v_.y() = config.perching_vy;
      perching_v_.z() = config.perching_vz;
      perching_axis_.x() = config.perching_axis_x;
      perching_axis_.y() = config.perching_axis_y;
      perching_axis_.z() = config.perching_axis_z;
      perching_theta_ = config.perching_theta;
      
      // Update initial state from dynamic reconfigure
      init_p_.x() = config.init_x;
      init_p_.y() = config.init_y;
      init_p_.z() = config.init_z;

      // Debug
      debug_replan_ = config.replan;

      if (trajOptPtr_) {
        // Optimization Weights
        trajOptPtr_->updateOptimizationWeights(config.rhoT, config.rhoP, config.rhoV, config.rhoA,
                                              config.rhoVt, config.rhoThrust, config.rhoOmega,
                                              config.rhoPerchingCollision);
        
        // Physical Params
        trajOptPtr_->updatePhysicalParams(config.K, config.vmax, config.amax, config.thrust_max, config.thrust_min, config.omega_max, config.omega_yaw_max);

        // Perception Params
        trajOptPtr_->setUsePerception(config.use_perception);
        trajOptPtr_->updatePerceptionParams(config.rhoPerception,
                                            config.perception_dmin,
                                            config.perception_dmax);
        
        // Camera Params
        Eigen::AngleAxisd Rx(config.R_bc_roll, Eigen::Vector3d::UnitX());
        Eigen::AngleAxisd Ry(config.R_bc_pitch, Eigen::Vector3d::UnitY());
        Eigen::AngleAxisd Rz(config.R_bc_yaw, Eigen::Vector3d::UnitZ());
        Eigen::Quaterniond q_bc(Rz * Ry * Rx);
        Eigen::Vector3d t_bc(config.t_bc_x, config.t_bc_y, config.t_bc_z);
        trajOptPtr_->updateCameraParams(config.cam_fx, config.cam_fy, config.cam_cx, config.cam_cy,
                                        q_bc, t_bc);
                                        
        // Viz Params
        trajOptPtr_->updateVizParams(config.vis_perception, config.vis_perception_every_n, config.vis_perception_prefix);
        
        // TrajOpt Debug
        trajOptPtr_->setPauseDebug(config.pause_debug);

        traj_pub_ = nh.advertise<quadrotor_msgs::PolynomialTrajectory>("trajectory", 50);
      }
    };
    dyn_server_->setCallback(cb);

    plan_timer_ = nh.createTimer(ros::Duration(1.0 / plan_hz_), &Nodelet::debug_timer_callback, this);

    triger_sub_ = nh.subscribe<geometry_msgs::PoseStamped>("triger", 10, &Nodelet::triger_callback, this, ros::TransportHints().tcpNoDelay());
    odom_sub_ = nh.subscribe<nav_msgs::Odometry>("/iris_0/mavros/local_position/odom", 10, &Nodelet::odom_callback, this, ros::TransportHints().tcpNoDelay());
    ROS_WARN("Planning node initialized!");
  }

 public:
  void onInit(void) {
    ros::NodeHandle nh(getMTPrivateNodeHandle());
    initThread_ = std::thread(std::bind(&Nodelet::init, this, nh));
  }
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

}  // namespace planning

#include <pluginlib/class_list_macros.h>
PLUGINLIB_EXPORT_CLASS(planning::Nodelet, nodelet::Nodelet);