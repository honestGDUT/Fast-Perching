import re

with open("src/planning/src/planning_nodelet.cpp", "r") as f:
    text = f.read()

# Replace block in debug_timer_callback
old_eval_block = """    if (targetEstimatorPtr_ && targetEstimatorPtr_->getAckermannState(ack_state)) {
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

    } else if (targetEstimatorPtr_ && targetEstimatorPtr_->getTargetState(real_p, real_v)) {"""

new_eval_block = """    bool use_ackermann = false;
    if (targetEstimatorPtr_ && targetEstimatorPtr_->getAckermannState(ack_state)) {
      use_ackermann = true;
      double dist = (iniState.col(0) - ack_state.pos).norm();
      double T_pred = std::min(3.0, std::max(0.0, dist / 1.5));
      double dt_pred = 0.05;
      std::vector<double> t_seq;
      std::vector<Eigen::Vector3d> p_seq, v_seq, a_seq;
      std::vector<double> yaw_seq;
      
      // 动态补偿需要更长的前瞻时间（给BVP初值提供有效数据），所以预测15秒
      ack_predictor_->predict(ack_state, 15.0, dt_pred, t_seq, p_seq, v_seq, a_seq, yaw_seq);
      target_platform_->updateTrajectory(t_seq, p_seq, yaw_seq);

      yaw_end = target_platform_->getYaw(T_pred);
      target_v = target_platform_->getVel(0); // 仅作为参考
      target_p = target_platform_->getPos(0);

      ROS_INFO_THROTTLE(1.0, "[Planning] Ackermann Dynamic Curve Compensation ON! dist=%.1fm", dist);

    } else if (targetEstimatorPtr_ && targetEstimatorPtr_->getTargetState(real_p, real_v)) {"""

text = text.replace(old_eval_block, new_eval_block)

old_generate_call = """    std::cout << "land_q: "
              << land_q.w() << ","
              << land_q.x() << ","
              << land_q.y() << ","
              << land_q.z() << "," << std::endl;

    generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_p, target_v, land_q, 10, traj);"""

new_generate_call = """    std::cout << "land_q: "
              << land_q.w() << ","
              << land_q.x() << ","
              << land_q.y() << ","
              << land_q.z() << "," << std::endl;

    traj_opt::TargetStateFunc target_state_func = [&](double t_pred, Eigen::Vector3d& tp, Eigen::Vector3d& tv, Eigen::Vector3d& ta, double& tyaw) {
        if (use_ackermann) {
            tp = target_platform_->getPos(t_pred);
            tv = target_platform_->getVel(t_pred);
            ta = target_platform_->getAcc(t_pred);
            tyaw = target_platform_->getYaw(t_pred);
        } else {
            tp = target_p + target_v * t_pred;
            tv = target_v;
            ta.setZero();
            tyaw = yaw_end;
        }
    };

    generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_state_func, perching_axis_, perching_theta_, 10, traj);"""

text = text.replace(old_generate_call, new_generate_call)

# the replan part
old_replan_block = """            target_v = V_end;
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
        std::cout << "iniState: \\n"
                  << iniState << std::endl;
        std::cout << "target_p: " << target_p.transpose() << std::endl;
        std::cout << "target_v: " << target_v.transpose() << std::endl;
        trajOptPtr_->generate_traj(iniState, target_p, target_v, land_q, 10, traj, t);"""

new_replan_block = """            target_v = target_platform_->getVel(0); // reference
            target_p = target_platform_->getPos(0); // reference
          } else if (targetEstimatorPtr_->getTargetState(real_p, real_v)) {
            target_p = real_p;
            target_v = real_v;
            use_ackermann = false; // Override since it's CV target now if ackermann fails
          }
        }

        iniState.col(0) = traj.getPos(t);
        iniState.col(1) = traj.getVel(t);
        iniState.col(2) = traj.getAcc(t);
        iniState.col(3) = traj.getJer(t);
        std::cout << "iniState: \\n"
                  << iniState << std::endl;
        std::cout << "target_p: " << target_p.transpose() << std::endl;
        std::cout << "target_v: " << target_v.transpose() << std::endl;
        
        traj_opt::TargetStateFunc target_state_func_replan = [&](double t_pred, Eigen::Vector3d& tp, Eigen::Vector3d& tv, Eigen::Vector3d& ta, double& tyaw) {
            // Note: Replanning time prediction continues from 0 since it generates a new T span
            if (use_ackermann) {
                tp = target_platform_->getPos(t_pred);
                tv = target_platform_->getVel(t_pred);
                ta = target_platform_->getAcc(t_pred);
                tyaw = target_platform_->getYaw(t_pred);
            } else {
                tp = target_p + target_v * t_pred;
                tv = target_v;
                ta.setZero();
                tyaw = yaw_end;
            }
        };

        trajOptPtr_->generate_traj(iniState, target_state_func_replan, perching_axis_, perching_theta_, 10, traj, t);"""

text = text.replace(old_replan_block, new_replan_block)

with open("src/planning/src/planning_nodelet.cpp", "w") as f:
    f.write(text)

