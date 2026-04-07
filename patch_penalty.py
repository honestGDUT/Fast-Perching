import re

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/traj_opt/src/traj_opt_perching.cc", "r") as f:
    text = f.read()

# Replace the zeroing block + floor block until the omega_yaw block
old_body = """      grad_p.setZero();
      grad_v.setZero();
      grad_a.setZero();
      grad_j.setZero();
      grad_tmp3.setZero();
      cost_inner = 0.0;

      // Debug: pinpoint which penalty yields non-finite cost (leads to ret:-1004).
      auto dbgCostCheck = [&](const char* stage, const double cval) {
        if (std::isfinite(cval)) {
          return;
        }
        static ros::Time last(0);
        const ros::Time now = ros::Time::now();
        if ((now - last).toSec() < 1.0) {
          return;
        }
        last = now;
        ROS_ERROR_STREAM("[cost-debug] nonfinite at " << stage
                                             << " (piece i=" << i << ", sample j=" << j
                                             << ", alpha=" << alpha << ")"
                                             << " pos=" << pos.transpose()
                                             << " vel=" << vel.transpose()
                                             << " acc=" << acc.transpose()
                                             << " jer=" << jer.transpose()
                                             << " val=" << cval);
      };

      double dur2now = (i + alpha) * mincoOpt_.t(1);
      Eigen::Vector3d car_p = car_p_ + car_v_ * dur2now;

      if (grad_cost_floor(pos, grad_tmp, cost_tmp)) {
        grad_p += grad_tmp;
        cost_inner += cost_tmp;
        dbgCostCheck("floor.cost_tmp", cost_tmp);
      }"""

new_body = """      grad_p.setZero();
      grad_v.setZero();
      grad_a.setZero();
      grad_j.setZero();
      
      Eigen::Vector3d grad_car_p_total = Eigen::Vector3d::Zero();
      cost_inner = 0.0;

      // Debug: pinpoint which penalty yields non-finite cost (leads to ret:-1004).
      auto dbgCostCheck = [&](const char* stage, const double cval) {
        if (std::isfinite(cval)) {
          return;
        }
        static ros::Time last(0);
        const ros::Time now = ros::Time::now();
        if ((now - last).toSec() < 1.0) {
          return;
        }
        last = now;
        ROS_ERROR_STREAM("[cost-debug] nonfinite at " << stage
                                             << " (piece i=" << i << ", sample j=" << j
                                             << ", alpha=" << alpha << ")"
                                             << " pos=" << pos.transpose()
                                             << " vel=" << vel.transpose()
                                             << " acc=" << acc.transpose()
                                             << " jer=" << jer.transpose()
                                             << " val=" << cval);
      };

      double dur2now = (i + alpha) * mincoOpt_.t(1);
      Eigen::Vector3d car_p = car_p_ + car_v_ * dur2now;

      if (grad_cost_floor(pos, car_p, grad_tmp, grad_tmp3, cost_tmp)) {
        grad_p += grad_tmp;
        grad_car_p_total += grad_tmp3;
        cost_inner += cost_tmp;
        dbgCostCheck("floor.cost_tmp", cost_tmp);
      }"""

text = text.replace(old_body, new_body)

old_perception_collision = """      if (use_perception_) {
        if (pause_debug_) {
          finiteDiffCheckPerception(*this, pos, acc, car_p);
        }
        if (grad_cost_perception(pos, acc, car_p,
                                 grad_tmp, grad_tmp2, grad_tmp3,
                                 cost_tmp)) {
          grad_p += grad_tmp;
          grad_a += grad_tmp2;
          cost_inner += cost_tmp;
          dbgCostCheck("perception.cost_tmp", cost_tmp);
        }

        // low-frequency visualization hook (works even when cost returns false)
        if (vis_perception_ && (iter_times_ % std::max(1, vis_perception_every_n_) == 0) && j == innerLoop / 2) {
          Eigen::Vector2d uv_norm, uv_px;
          double x_cam = 0.0;
          bool ok = projectTargetToUvNorm(pos, acc, car_p, uv_norm, uv_px, x_cam);
          bool in_fov_guess = false;
          if (ok && x_cam > 0.0) {
            // consistent with earlier fov visualization bounds
            in_fov_guess = (std::abs(uv_norm.x()) <= 0.82) && (std::abs(uv_norm.y()) <= 0.64);
          }
          publishPerceptionViz(pos, acc, car_p, in_fov_guess);
        }
      }

      if (grad_cost_perching_collision(pos, acc, car_p,
                                       grad_tmp, grad_tmp2, grad_tmp3,
                                       cost_tmp)) {
        grad_p += grad_tmp;
        grad_a += grad_tmp2;
        cost_inner += cost_tmp;
        dbgCostCheck("perching_collision.cost_tmp", cost_tmp);
      }
      double grad_car_t = grad_tmp3.dot(car_v_);"""

new_perception_collision = """      if (use_perception_) {
        if (pause_debug_) {
          finiteDiffCheckPerception(*this, pos, acc, car_p);
        }
        if (grad_cost_perception(pos, acc, car_p,
                                 grad_tmp, grad_tmp2, grad_tmp3,
                                 cost_tmp)) {
          grad_p += grad_tmp;
          grad_a += grad_tmp2;
          grad_car_p_total += grad_tmp3;
          cost_inner += cost_tmp;
          dbgCostCheck("perception.cost_tmp", cost_tmp);
        }

        // low-frequency visualization hook (works even when cost returns false)
        if (vis_perception_ && (iter_times_ % std::max(1, vis_perception_every_n_) == 0) && j == innerLoop / 2) {
          Eigen::Vector2d uv_norm, uv_px;
          double x_cam = 0.0;
          bool ok = projectTargetToUvNorm(pos, acc, car_p, uv_norm, uv_px, x_cam);
          bool in_fov_guess = false;
          if (ok && x_cam > 0.0) {
            // consistent with earlier fov visualization bounds
            in_fov_guess = (std::abs(uv_norm.x()) <= 0.82) && (std::abs(uv_norm.y()) <= 0.64);
          }
          publishPerceptionViz(pos, acc, car_p, in_fov_guess);
        }
      }

      if (grad_cost_perching_collision(pos, acc, car_p,
                                       grad_tmp, grad_tmp2, grad_tmp3,
                                       cost_tmp)) {
        grad_p += grad_tmp;
        grad_a += grad_tmp2;
        grad_car_p_total += grad_tmp3;
        cost_inner += cost_tmp;
        dbgCostCheck("perching_collision.cost_tmp", cost_tmp);
      }
      double grad_car_t = grad_car_p_total.dot(car_v_);"""

if old_perception_collision in text:
    text = text.replace(old_perception_collision, new_perception_collision)
else:
    print("Warning: second block not found")

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/traj_opt/src/traj_opt_perching.cc", "w") as f:
    f.write(text)

