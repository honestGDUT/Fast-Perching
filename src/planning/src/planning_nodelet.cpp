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
  
  // Sine curve simulation
  double perching_a_amp_x_ = 0.0;
  double perching_a_amp_y_ = 0.0;
  double perching_a_amp_z_ = 0.0;
  double perching_a_freq_ = 0.0;
  
  // Initial state for replanning debug
  Eigen::Vector3d init_p_;

  Trajectory traj_poly_;
  ros::Time replan_stamp_;
  int traj_id_ = 0;
  bool wait_hover_ = true;
  bool force_hover_ = true;

  int plan_hz_ = 20;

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
  }

  void debug_timer_callback(const ros::TimerEvent& event) {
    if (!triger_received_) {
      return;
    }
    Eigen::MatrixXd iniState;
    iniState.setZero(3, 4);
    bool generate_new_traj_success = false;
    Trajectory traj;
    Eigen::Vector3d target_p, target_v;
    Eigen::Quaterniond target_q;
    Eigen::Quaterniond land_q(1, 0, 0, 0);

    iniState.setZero();
    if (has_odom_) {
      iniState.col(0) = odom_p_;
    } else {
      iniState.col(0) = init_p_;
    }
    iniState.col(1) = perching_v_;
    
    // --- Update Target State from Perception or Config ---
    target_p = perching_p_;
    target_v = perching_v_;

    Eigen::Vector3d real_p, real_v;
    if (targetEstimatorPtr_ && targetEstimatorPtr_->getTargetState(real_p, real_v)) {
      target_p = real_p;
      target_v = real_v;
      //target_v.x() = 0.788;
      ROS_INFO_THROTTLE(1.0, "[Planning] Using Real Target: P=%.2f %.2f %.2f", 
                        target_p.x(), target_p.y(), target_p.z());
    } else {
      ROS_WARN_THROTTLE(5.0, "[Planning] Target lost or not init. Using Virtual Target.");
    }
    // ---------------------------------------------------

    target_q.x() = 0.0;
    target_q.y() = 0.0;
    target_q.z() = 0.0;
    target_q.w() = 1.0;

    Eigen::Vector3d axis = perching_axis_.normalized();
    double theta = perching_theta_ * 0.5;
    land_q.w() = cos(theta);
    land_q.x() = axis.x() * sin(theta);
    land_q.y() = axis.y() * sin(theta);
    land_q.z() = axis.z() * sin(theta);
    land_q = target_q * land_q;

    std::cout << "iniState: \n"
              << iniState << std::endl;
    std::cout << "target_p: " << target_p.transpose() << std::endl;
    std::cout << "target_v: " << target_v.transpose() << std::endl;
    std::cout << "land_q: "
              << land_q.w() << ","
              << land_q.x() << ","
              << land_q.y() << ","
              << land_q.z() << "," << std::endl;

    Eigen::Vector3d init_target_a(
      perching_a_amp_x_ * sin(0.0),
      perching_a_amp_y_ * sin(0.0),
      perching_a_amp_z_ * sin(0.0)
    );
    if(targetEstimatorPtr_) { init_target_a.setZero(); }

    generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_p, target_v, init_target_a, land_q, 10, traj);
    if (generate_new_traj_success) {
      visPtr_->visualize_traj(traj, "traj");

      Eigen::Vector3d tail_pos = traj.getPos(traj.getTotalDuration());
      Eigen::Vector3d tail_vel = traj.getVel(traj.getTotalDuration());
      visPtr_->visualize_arrow(tail_pos, tail_pos + 0.5 * tail_vel, "tail_vel");

      // publish generated trajectory as PolynomialTrajectory
      if (traj_pub_) {
        std::cout << "Publishing  trajectory msg" << std::endl;
        quadrotor_msgs::PolynomialTrajectory traj_msg;
        traj_msg = traj2msg(traj);
        traj_pub_.publish(traj_msg);
      }
    }
    if (!generate_new_traj_success) {
      triger_received_ = false;
      return;
      // assert(false);
    }

    // NOTE run vis
    // hopf fiberation
    auto v2q = [](const Eigen::Vector3d& v, Eigen::Quaterniond& q) -> bool {
      double a = v.x();
      double b = v.y();
      double c = v.z();
      if (c == -1) {
        return false;
      }
      double d = 1.0 / sqrt(2.0 * (1 + c));
      q.w() = (1 + c) * d;
      q.x() = -b * d;
      q.y() = a * d;
      q.z() = 0;
      return true;
    };

    auto f_DN = [](const Eigen::Vector3d& x) {
      double x_norm_2 = x.squaredNorm();
      return (Eigen::MatrixXd::Identity(3, 3) - x * x.transpose() / x_norm_2) / sqrt(x_norm_2);
    };
    // auto f_D2N = [](const Eigen::Vector3d& x, const Eigen::Vector3d& y) {
    //   double x_norm_2 = x.squaredNorm();
    //   double x_norm_3 = x_norm_2 * x.norm();
    //   Eigen::MatrixXd A = (3 * x * x.transpose() / x_norm_2 - Eigen::MatrixXd::Identity(3, 3));
    //   return (A * y * x.transpose() - x * y.transpose() - x.dot(y) * Eigen::MatrixXd::Identity(3, 3)) / x_norm_3;
    // };

    nav_msgs::Odometry msg;
    msg.header.frame_id = "world";
    double dt = 0.001;
    Eigen::Quaterniond q_last;
    double max_omega = 0;
    double global_t = 0.0;
    for (double t = 0; t <= traj.getTotalDuration(); t += dt, global_t += dt) {
      ros::Duration(dt).sleep();
      // drone
      Eigen::Vector3d p = traj.getPos(t);
      Eigen::Vector3d a = traj.getAcc(t);
      Eigen::Vector3d j = traj.getJer(t);
      Eigen::Vector3d g(0, 0, -9.8);
      Eigen::Vector3d thrust = a - g;

      // std::cout << p.x() << " , " << p.z() << " , ";

      Eigen::Vector3d zb = thrust.normalized();
      {
        // double a = zb.x();
        // double b = zb.y();
        // double c = zb.z();
        Eigen::Vector3d zb_dot = f_DN(thrust) * j;
        double omega12 = zb_dot.norm();
        // if (omega12 > 3.1) {
        //   std::cout << "omega: " << omega12 << "rad/s  t: " << t << std::endl;
        // }
        if (omega12 > max_omega) {
          max_omega = omega12;
        }
        // double a_dot = zb_dot.x();
        // double b_dot = zb_dot.y();
        // double omega3 = (b * a_dot - a * b_dot) / (1 + c);
        // std::cout << "jer: " << j.transpose() << std::endl;
        // std::cout << "omega12: " << zb_dot.norm() << std::endl;
        // std::cout << "omega3: " << omega3 << std::endl;
        // std::cout << thrust.x() << " , " << thrust.z() << " , ";
        // double omega2 = zb_dot.x() - zb.x() * zb_dot.z() / (zb.z() + 1);
        // std::cout << omega2 << std::endl;
        // std::cout << zb_dot.norm() << std::endl;
      }

      Eigen::Quaterniond q;
      bool no_singlarity = v2q(zb, q);
      Eigen::MatrixXd R_dot = (q.toRotationMatrix() - q_last.toRotationMatrix()) / dt;
      Eigen::MatrixXd omega_M = q.toRotationMatrix().transpose() * R_dot;
      // std::cout << "omega_M: \n" << omega_M << std::endl;
      Eigen::Vector3d omega_real;
      omega_real.x() = -omega_M(1, 2);
      omega_real.y() = omega_M(0, 2);
      omega_real.z() = -omega_M(0, 1);
      // std::cout << "omega_real: " << omega_real.transpose() << std::endl;
      q_last = q;
      if (no_singlarity) {
        msg.pose.pose.position.x = p.x();
        msg.pose.pose.position.y = p.y();
        msg.pose.pose.position.z = p.z();
        msg.pose.pose.orientation.w = q.w();
        msg.pose.pose.orientation.x = q.x();
        msg.pose.pose.orientation.y = q.y();
        msg.pose.pose.orientation.z = q.z();
        msg.header.stamp = ros::Time::now();
        visPtr_->visualize_traj(traj, "traj");
        visPtr_->pub_msg(msg, "odom");
      }
      // target
      Eigen::Vector3d fake_target_a;
      fake_target_a.x() = perching_a_amp_x_ * sin(2 * M_PI * perching_a_freq_ * global_t);
      fake_target_a.y() = perching_a_amp_y_ * sin(2 * M_PI * perching_a_freq_ * global_t);
      fake_target_a.z() = perching_a_amp_z_ * sin(2 * M_PI * perching_a_freq_ * global_t);
      
      target_v = target_v + fake_target_a * dt; // Update the tracking velocity
      target_p = target_p + target_v * dt;
      msg.pose.pose.position.x = target_p.x();
      msg.pose.pose.position.y = target_p.y();
      msg.pose.pose.position.z = target_p.z();
      msg.pose.pose.orientation.w = land_q.w();
      msg.pose.pose.orientation.x = land_q.x();
      msg.pose.pose.orientation.y = land_q.y();
      msg.pose.pose.orientation.z = land_q.z();
      msg.header.stamp = ros::Time::now();
      visPtr_->pub_msg(msg, "target_odom");
      if (trajOptPtr_->check_collilsion(p, a, target_p)) {
        std::cout << "collide!  t: " << t << std::endl;
      }
      // TODO replan
      if (debug_replan_ && t > 1.0 / plan_hz_ && traj.getTotalDuration() > 0.5) {
        // ros::Duration(3.0).sleep();

        if (targetEstimatorPtr_) {
          Eigen::Vector3d real_p, real_v;
          if (targetEstimatorPtr_->getTargetState(real_p, real_v)) {
            target_p = real_p;
            target_v = real_v;
          }
        }

        iniState.col(0) = traj.getPos(t);
        iniState.col(1) = traj.getVel(t);
        iniState.col(2) = traj.getAcc(t);
        iniState.col(3) = traj.getJer(t);
        std::cout << "iniState: \n"
                  << iniState << std::endl;
        std::cout << "target_p: " << target_p.transpose() << std::endl;
        std::cout << "target_v: " << target_v.transpose() << std::endl;
        trajOptPtr_->generate_traj(iniState, target_p, target_v, fake_target_a, land_q, 10, traj, t);
        visPtr_->visualize_traj(traj, "traj");

        quadrotor_msgs::PolynomialTrajectory traj_msg;
        traj_msg = traj2msg(traj);
        traj_pub_.publish(traj_msg);

        t = 0;
        std::cout << "max omega: " << max_omega << std::endl;
      }
    }
    std::cout << "Final Position: " << traj.getPos(traj.getTotalDuration()).transpose() << std::endl;
    std::cout << "tailV: " << traj.getVel(traj.getTotalDuration()).transpose() << std::endl;
    std::cout << "max thrust: " << traj.getMaxThrust() << std::endl;
    std::cout << "max Vel: " << traj.getMaxVelRate() << std::endl;
    std::cout << "max Acc: " << traj.getMaxAccRate() << std::endl;
    std::cout << "max omega: " << max_omega << std::endl;
    std::cout << "highest posx, posy, posz: " << traj.getHighestPos().transpose() << std::endl;

    triger_received_ = false;
  }

  void init(ros::NodeHandle& nh) {
    // set parameters of planning
    nh.getParam("replan", debug_replan_);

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
    
    nh.getParam("perching_a_amp_x", perching_a_amp_x_);
    nh.getParam("perching_a_amp_y", perching_a_amp_y_);
    nh.getParam("perching_a_amp_z", perching_a_amp_z_);
    nh.getParam("perching_a_freq", perching_a_freq_);
    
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
      perching_a_amp_x_ = config.perching_a_amp_x;
      perching_a_amp_y_ = config.perching_a_amp_y;
      perching_a_amp_z_ = config.perching_a_amp_z;
      perching_a_freq_  = config.perching_a_freq;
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