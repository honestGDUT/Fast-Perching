with open("src/planning/src/planning_nodelet.cpp", "r") as f:
    text = f.read()

# Exact string search
start_str = "void debug_timer_callback(const ros::TimerEvent& event) {"
end_str = "    triger_received_ = false;\n  }\n\n  void init(ros::NodeHandle& nh) {"

start_idx = text.find(start_str)
end_idx = text.find(end_str)

if start_idx != -1 and end_idx != -1:
    new_callback = """void debug_timer_callback(const ros::TimerEvent& event) {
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

    // Update Target State based on curve curve_type_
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

    Eigen::Vector3d target_p = current_target_p_;
    Eigen::Vector3d target_v = current_target_v_;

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
    Eigen::AngleAxisd Rz(target_yaw_, Eigen::Vector3d::UnitZ());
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
    visPtr_->pub_msg(msg, "target_odom");

    // Optional: Drone state sim visualization if not flying real/HITL
    if (!has_odom_ && traj_poly_.getTotalDuration() > 0) {
      Eigen::Vector3d p;
      Eigen::Vector3d a;
      Eigen::Vector3d j;
      if (traj_poly_.getTotalDuration() > dt) {
        p = traj_poly_.getPos(dt);
        a = traj_poly_.getAcc(dt);
        j = traj_poly_.getJer(dt);
      } else {
        p = traj_poly_.getPos(0);
        a = traj_poly_.getAcc(0);
        j = traj_poly_.getJer(0);
      }
      Eigen::Vector3d g(0, 0, -9.8);
      Eigen::Vector3d thrust = a - g;
      
      auto v2q = [](const Eigen::Vector3d& v, Eigen::Quaterniond& q) -> bool {
        double a = v.x();
        double b = v.y();
        double c = v.z();
        if (c == -1) return false;
        double d = 1.0 / sqrt(2.0 * (1 + c));
        q.w() = (1 + c) * d;
        q.x() = -b * d;
        q.y() = a * d;
        q.z() = 0;
        return true;
      };

      Eigen::Vector3d zb = thrust.normalized();
      Eigen::Quaterniond q;
      if(v2q(zb, q)) {
         msg.pose.pose.position.x = p.x();
         msg.pose.pose.position.y = p.y();
         msg.pose.pose.position.z = p.z();
         msg.pose.pose.orientation.w = q.w();
         msg.pose.pose.orientation.x = q.x();
         msg.pose.pose.orientation.y = q.y();
         msg.pose.pose.orientation.z = q.z();
         msg.header.stamp = ros::Time::now();
         visPtr_->pub_msg(msg, "odom");
      }
    }
  }

  void init(ros::NodeHandle& nh) {"""
    
    new_text = text[:start_idx] + new_callback + text[end_idx + len(end_str):]
    with open("src/planning/src/planning_nodelet.cpp", "w") as f:
        f.write(new_text)
    print("OK")
else:
    print("Not found.", start_idx, end_idx)
