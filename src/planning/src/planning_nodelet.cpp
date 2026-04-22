#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <nodelet/nodelet.h>
#include <ros/package.h>
#include <ros/ros.h>
#include <std_msgs/Empty.h>
#include <quadrotor_msgs/PolynomialTrajectory.h>
#include <traj_opt/traj_opt.h>
#include <planning/target_estimator.hpp>
#include <planning/target_platform.h>
#include <planning/ackerman_predictor.h>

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

  std::shared_ptr<AckermannPredictor> ack_predictor_;
  std::shared_ptr<TargetPlatform> target_platform_;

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

  std::vector<Eigen::Vector3d> simulated_path_; // 用于纯仿真下记录并显示真实的拖尾历史轨迹
  std::vector<std_msgs::ColorRGBA> simulated_path_colors_;
  ros::Publisher sim_colored_traj_pub_;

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

  ros::Publisher car_stop_pub_;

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

    double yaw_end = 0.0;
    AckermannState ack_state;
    Eigen::Vector3d real_p, real_v;
    if (targetEstimatorPtr_ && targetEstimatorPtr_->getAckermannState(ack_state)) {
      double dist = (iniState.col(0) - ack_state.pos).norm();
      double T_pred = std::min(3.0, std::max(0.0, dist / 1.5));
      double dt_pred = 0.05;
      std::vector<double> t_seq;
      std::vector<Eigen::Vector3d> p_seq, v_seq, a_seq;
      std::vector<double> yaw_seq;
      
      // 预测并更新多项式轨迹
      ack_predictor_->predict(ack_state, T_pred + 2.0, dt_pred, t_seq, p_seq, v_seq, a_seq, yaw_seq);
      target_platform_->updateTrajectory(t_seq, p_seq, yaw_seq);

      // 根据预估飞行时间提取目标点状态
      Eigen::Vector3d P_end = target_platform_->getPos(T_pred);
      Eigen::Vector3d V_end = target_platform_->getVel(T_pred);
      yaw_end = target_platform_->getYaw(T_pred);

      // 对现有MINCO的 CV 模型进行欺骗，使得终点完全吻合
      target_v = V_end;
      target_p = P_end - target_v * T_pred;

      ROS_INFO_THROTTLE(1.0, "[Planning] Ackermann: dist=%.1fm, T_pred=%.2fs", dist, T_pred);

    } else if (targetEstimatorPtr_ && targetEstimatorPtr_->getTargetState(real_p, real_v) && false) {
      target_p = real_p;
      target_v = real_v;
      ROS_INFO_THROTTLE(1.0, "[Planning] Using CV Target: P=%.2f %.2f %.2f", 
                        target_p.x(), target_p.y(), target_p.z());
    } else {
      ROS_WARN_THROTTLE(5.0, "[Planning] Target lost or not init. Using Virtual Target.");
    }
    // ---------------------------------------------------

    target_q = Eigen::Quaterniond(Eigen::AngleAxisd(yaw_end, Eigen::Vector3d::UnitZ()));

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

    traj_opt::TargetStateFunc target_state_func = [this, target_p, target_v, land_q](double t_pred, Eigen::Vector3d& tp, Eigen::Vector3d& tv, Eigen::Vector3d& ta, double& tyaw) {
        AckermannState ack_state;
        if (this->targetEstimatorPtr_ && this->targetEstimatorPtr_->getAckermannState(ack_state)) {
            tp = this->target_platform_->getPos(t_pred);
            tv = this->target_platform_->getVel(t_pred);
            ta = this->target_platform_->getAcc(t_pred);
            tyaw = this->target_platform_->getYaw(t_pred);
        } else {
            tp = target_p + target_v * t_pred;
            tv = target_v;
            ta.setZero();
            tyaw = 0.0;
        }
    };
        generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_state_func, perching_axis_, perching_theta_, 10, traj);

    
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
    for (double t = 0; t <= traj.getTotalDuration(); t += dt) {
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
      // { 获取当前时刻 t 阿克曼小车的真实动态位置和姿态 }
      Eigen::Vector3d dyn_target_p = target_p;
      Eigen::Quaterniond dyn_land_q = land_q;
      if (target_platform_) {
          dyn_target_p = target_platform_->getPos(t);
          double dyn_yaw = target_platform_->getYaw(t);
          Eigen::Quaterniond dyn_target_q(Eigen::AngleAxisd(dyn_yaw, Eigen::Vector3d::UnitZ()));
          Eigen::Vector3d axis = perching_axis_.normalized();
          double theta = perching_theta_ * 0.5;
          Eigen::Quaterniond lq(cos(theta), axis.x()*sin(theta), axis.y()*sin(theta), axis.z()*sin(theta));
          dyn_land_q = dyn_target_q * lq;
      }

      // target
      msg.pose.pose.position.x = dyn_target_p.x();
      msg.pose.pose.position.y = dyn_target_p.y();
      msg.pose.pose.position.z = dyn_target_p.z();
      msg.pose.pose.orientation.w = dyn_land_q.w();
      msg.pose.pose.orientation.x = dyn_land_q.x();
      msg.pose.pose.orientation.y = dyn_land_q.y();
      msg.pose.pose.orientation.z = dyn_land_q.z();
      msg.header.stamp = ros::Time::now();

      // ============== FOV 可视化检测 =================
      // 无人机当前姿态为 q, 假定下视角相机与无人机机系的 Pitch 偏置为 90 度
      Eigen::Quaterniond fov_offset_q(Eigen::AngleAxisd(1.57079632679, Eigen::Vector3d::UnitY()));
      Eigen::Quaterniond q_cam = q * fov_offset_q;
      // 把无人机到小车的相对位置投影到当前相机坐标系
      Eigen::Vector3d p_cam = q_cam.inverse() * (dyn_target_p - p);
      
      // 判断在不在视锥体内，因为此时前方是相机 X 轴，右方是 -Y，纵角对应 ±Z
      bool in_fov = false;
      if (p_cam.x() > 0.0 && p_cam.x() < 8.0) { // 最远距离
        if (std::abs(p_cam.y() / p_cam.x()) <= 1.0 && 
            std::abs(p_cam.z() / p_cam.x()) <= 0.75) {
          in_fov = true;
        }
      }

      // 给小车外部套一个带颜色的提示圆球 (如果在绿，不在红)
      if(visPtr_) {
          visPtr_->visualize_a_ball(dyn_target_p, 0.4, "target_in_fov", in_fov ? vis_utils::green : vis_utils::red, 0.8);
      }

      if (no_singlarity) {
        // --- 核心修复：纯仿真下累加历史轨迹并单独发布（带颜色） ---
        std_msgs::ColorRGBA point_color;
        point_color.a = 1.0;
        if (in_fov) {
            point_color.r = 0.0; point_color.g = 1.0; point_color.b = 0.0; // 绿色表示FOV内
        } else {
            point_color.r = 1.0; point_color.g = 0.0; point_color.b = 0.0; // 红色表示FOV外
        }
        
        simulated_path_.push_back(p);
        simulated_path_colors_.push_back(point_color);
        
        if (simulated_path_.size() > 10000) { // 防止内存爆炸
            simulated_path_.erase(simulated_path_.begin());
            simulated_path_colors_.erase(simulated_path_colors_.begin());
        }

        if (sim_colored_traj_pub_.getNumSubscribers() > 0) {
            visualization_msgs::Marker traj_color_msg;
            traj_color_msg.header.frame_id = "world";
            traj_color_msg.header.stamp = ros::Time::now();
            traj_color_msg.ns = "colored_traj";
            traj_color_msg.id = 0;
            traj_color_msg.type = visualization_msgs::Marker::LINE_STRIP;
            traj_color_msg.action = visualization_msgs::Marker::ADD;
            traj_color_msg.scale.x = 0.05; // 线宽

            if (simulated_path_.size() == simulated_path_colors_.size()) {
                traj_color_msg.points.reserve(simulated_path_.size());
                traj_color_msg.colors.reserve(simulated_path_colors_.size());
                for (size_t i = 0; i < simulated_path_.size(); ++i) {
                    geometry_msgs::Point pt;
                    pt.x = simulated_path_[i].x();
                    pt.y = simulated_path_[i].y();
                    pt.z = simulated_path_[i].z();
                    traj_color_msg.points.push_back(pt);
                    traj_color_msg.colors.push_back(simulated_path_colors_[i]);
                }
                sim_colored_traj_pub_.publish(traj_color_msg);
            }
        }
        // ---------------------------------------------
      }
      // ==============================================

      if (trajOptPtr_->check_collilsion(dyn_land_q.toRotationMatrix().col(2), p, dyn_target_p, a)) {
        std::cout << "collide!  t: " << t << std::endl;
      }
      // TODO replan
      if (debug_replan_ && t > 1.0 / plan_hz_ && traj.getTotalDuration() > 0.5) {
        // ros::Duration(3.0).sleep();

        if (targetEstimatorPtr_) {
          AckermannState ack_state;
          Eigen::Vector3d real_p, real_v;
          if (targetEstimatorPtr_->getAckermannState(ack_state)) {
            double dist = (iniState.col(0) - ack_state.pos).norm();
            double T_pred = std::min(1.0, std::max(0.0, dist /2));
            double dt_pred = 0.05;
            std::vector<double> t_seq;
            std::vector<Eigen::Vector3d> p_seq, v_seq, a_seq;
            std::vector<double> yaw_seq;
            
            ack_predictor_->predict(ack_state, T_pred + 2.0, dt_pred, t_seq, p_seq, v_seq, a_seq, yaw_seq);
            target_platform_->updateTrajectory(t_seq, p_seq, yaw_seq);

            Eigen::Vector3d P_end = target_platform_->getPos(T_pred);
            Eigen::Vector3d V_end = target_platform_->getVel(T_pred);
            double yaw_end = target_platform_->getYaw(T_pred);

            target_v = V_end;
            target_p = P_end - target_v * T_pred;
            
            // Replan orientation based on yaw (using same yaw to land_q mapping)
            Eigen::Quaterniond target_q(Eigen::AngleAxisd(yaw_end, Eigen::Vector3d::UnitZ()));
            Eigen::Vector3d axis = perching_axis_.normalized();
            double theta = perching_theta_ * 0.5;
            Eigen::Quaterniond lq(cos(theta), axis.x()*sin(theta), axis.y()*sin(theta), axis.z()*sin(theta));
            land_q = target_q * lq;

          } else if (targetEstimatorPtr_->getTargetState(real_p, real_v)) {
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
        traj_opt::TargetStateFunc target_state_func_replan = [this, target_p, target_v, land_q](double t_pred, Eigen::Vector3d& tp, Eigen::Vector3d& tv, Eigen::Vector3d& ta, double& tyaw) {
            AckermannState ack_state;
            if (this->targetEstimatorPtr_ && this->targetEstimatorPtr_->getAckermannState(ack_state)) {
                tp = this->target_platform_->getPos(t_pred);
                tv = this->target_platform_->getVel(t_pred);
                ta = this->target_platform_->getAcc(t_pred);
                tyaw = this->target_platform_->getYaw(t_pred);
            } else {
                tp = target_p + target_v * t_pred;
                tv = target_v;
                ta.setZero();
                tyaw = 0.0;
            }
        };
        trajOptPtr_->generate_traj(iniState, target_state_func_replan, perching_axis_, perching_theta_, 10, traj, t);
        visPtr_->visualize_traj(traj, "traj");

        quadrotor_msgs::PolynomialTrajectory traj_msg;
        traj_msg = traj2msg(traj);
        traj_pub_.publish(traj_msg);

        t = 0;
        std::cout << "max omega: " << max_omega << std::endl;
      }
    }
    
    // Check if we are close enough at the end of the trajectory
    if (targetEstimatorPtr_) {
      AckermannState ack_state;
      if (targetEstimatorPtr_->getAckermannState(ack_state)) {
        double dist_xy = (traj.getPos(traj.getTotalDuration()).head<2>() - ack_state.pos.head<2>()).norm();
        double dist_z = std::abs(traj.getPos(traj.getTotalDuration()).z() - ack_state.pos.z());
        if (dist_xy < 0.5 && dist_z < 1.5) {
            std_msgs::Empty stop_msg;
            car_stop_pub_.publish(stop_msg);
            ROS_INFO("[Planning] Trajectory finished! XY: %.2fm, Z: %.2fm. Stopping car.", dist_xy, dist_z);
        }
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
    
    // Initial State defaults
    nh.param("init_x", init_p_.x(), 0.0);
    nh.param("init_y", init_p_.y(), 0.0);
    nh.param("init_z", init_p_.z(), 3.0);

    visPtr_ = std::make_shared<vis_utils::VisUtils>(nh);
    trajOptPtr_ = std::make_shared<traj_opt::TrajOpt>(nh);
    targetEstimatorPtr_ = std::make_shared<TargetEstimator>(nh);
    
    ack_predictor_ = std::make_shared<AckermannPredictor>();
    ack_predictor_->init(0.5); // Default wheelbase
    target_platform_ = std::make_shared<TargetPlatform>();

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
                                        
        // Funnel Params
        trajOptPtr_->updateFunnelParams(config.floor_z, config.floor_R_hover, config.floor_slope, config.floor_z_flight);

        // Cone Params
        trajOptPtr_->updateConeParams(config.rhoCone, config.cone_theta, config.cone_r0, config.logistic_k, config.logistic_d_th);

        // Viz Params
        trajOptPtr_->updateVizParams(config.vis_perception, config.vis_perception_every_n, config.vis_perception_prefix);
        
        // TrajOpt Debug
        trajOptPtr_->setPauseDebug(config.pause_debug);

        traj_pub_ = nh.advertise<quadrotor_msgs::PolynomialTrajectory>("trajectory", 50);
        sim_colored_traj_pub_ = nh.advertise<visualization_msgs::Marker>("simulated_colored_traj", 10);
      }
    };
    dyn_server_->setCallback(cb);

    plan_timer_ = nh.createTimer(ros::Duration(1.0 / plan_hz_), &Nodelet::debug_timer_callback, this);

    triger_sub_ = nh.subscribe<geometry_msgs::PoseStamped>("triger", 10, &Nodelet::triger_callback, this, ros::TransportHints().tcpNoDelay());
    odom_sub_ = nh.subscribe<nav_msgs::Odometry>("/iris_0/mavros/local_position/odom", 10, &Nodelet::odom_callback, this, ros::TransportHints().tcpNoDelay());
    car_stop_pub_ = nh.advertise<std_msgs::Empty>("/target/ackermann_sim_node/stop", 10);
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