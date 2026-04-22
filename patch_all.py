import os, re

TRAJOPT_H = "src/traj_opt/include/traj_opt/traj_opt.h"
TRAJOPT_CC = "src/traj_opt/src/traj_opt_perching.cc"

# 1. Modify headers
with open(TRAJOPT_H, "r") as f:
    h_text = f.read()

# Add tail_q_v to grad_cost_perching_collision
h_text = h_text.replace(
    "bool grad_cost_perching_collision(const Eigen::Vector3d& pos,",
    "bool grad_cost_perching_collision(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& pos,"
)
# Add tail_q_v to grad_cost_floor
h_text = h_text.replace(
    "bool grad_cost_floor(const Eigen::Vector3d& p,",
    "bool grad_cost_floor(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& p,"
)

with open(TRAJOPT_H, "w") as f:
    f.write(h_text)


# 2. Modify CC
with open(TRAJOPT_CC, "r") as f:
    cc_text = f.read()

# Fix grad_cost declarations in CC
cc_text = cc_text.replace(
    "bool TrajOpt::grad_cost_perching_collision(const Eigen::Vector3d& pos,",
    "bool TrajOpt::grad_cost_perching_collision(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& pos,"
)
cc_text = cc_text.replace(
    "bool TrajOpt::grad_cost_floor(const Eigen::Vector3d& p,",
    "bool TrajOpt::grad_cost_floor(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& p,"
)

# In grad_cost_*, a_i is expected to be -tail_q_v. But we passed it, so it will use the argument tail_q_v, blocking the static access dynamically!
# Note: we need to replace a_i = -tail_q_v_; to a_i = -tail_q_v; in both functions, though argument name shadows it so CC works fine.

# Replace static variables usage in CC by completely removing them!
cc_text = re.sub(r'static Eigen::Vector3d tail_q_v_\s*;', '', cc_text)
cc_text = cc_text.replace("static Eigen::Vector3d land_v_;", "")
cc_text = cc_text.replace("static Eigen::Vector3d v_t_x_, v_t_y_;", "")

# We need a helper to generate tail_q_v, land_v, v_t_x, v_t_y from target state.
helper_func = """static inline void evalDynamicTarget(const Eigen::Vector3d& car_vel, double car_yaw, 
    const Eigen::Vector3d& perching_axis, double perching_theta, double v_plus,
    Eigen::Vector3d& d_tail, Eigen::Vector3d& d_land_v, Eigen::Vector3d& d_v_x, Eigen::Vector3d& d_v_y) {
  Eigen::Quaterniond target_q(Eigen::AngleAxisd(car_yaw, Eigen::Vector3d::UnitZ()));
  Eigen::Vector3d axis = perching_axis.normalized();
  double theta = perching_theta * 0.5;
  Eigen::Quaterniond land_q = target_q * Eigen::Quaterniond(cos(theta), axis.x()*sin(theta), axis.y()*sin(theta), axis.z()*sin(theta));
  
  Eigen::MatrixXd R = land_q.toRotationMatrix();
  d_tail = R.col(2);
  d_land_v = car_vel - d_tail * v_plus;
  d_v_x = d_tail.cross(Eigen::Vector3d(0, 0, 1));
  if (d_v_x.squaredNorm() == 0) d_v_x = d_tail.cross(Eigen::Vector3d(0, 1, 0));
  d_v_x.normalize();
  d_v_y = d_tail.cross(d_v_x);
  d_v_y.normalize();
}

static inline void evalDynamicTargetOrientation(double car_yaw, const Eigen::Vector3d& perching_axis, double perching_theta, Eigen::Vector3d& d_tail) {
  Eigen::Quaterniond target_q(Eigen::AngleAxisd(car_yaw, Eigen::Vector3d::UnitZ()));
  Eigen::Vector3d axis = perching_axis.normalized();
  double theta = perching_theta * 0.5;
  Eigen::Quaterniond land_q = target_q * Eigen::Quaterniond(cos(theta), axis.x()*sin(theta), axis.y()*sin(theta), axis.z()*sin(theta));
  Eigen::MatrixXd R = land_q.toRotationMatrix();
  d_tail = R.col(2);
}
"""

cc_text = cc_text.replace("static void forwardTailV", helper_func + "\nstatic void forwardTailV")

# Remove old forwardTailV body
old_forwardTailV_block = """static void forwardTailV(const Eigen::Ref<const Eigen::Vector2d>& xy,
                         Eigen::Ref<Eigen::Vector3d> tailV) {
  tailV = land_v_ + xy.x() * v_t_x_ + xy.y() * v_t_y_;
}"""
cc_text = cc_text.replace(old_forwardTailV_block, "")
cc_text = cc_text.replace("forwardTailV(vt, tailV);", "") # remove dangling calls
cc_text = cc_text.replace("double grad_thrust = obj.mincoOpt_.gdTail.col(2).dot(tail_q_v_);", "double grad_thrust = obj.mincoOpt_.gdTail.col(2).dot(dyn_tail_q_v);")


# Find and replace all `tail_q_v_` in the visualization block of objectiveFunc
vis_block_old = """    Eigen::Vector3d car_pos, car_vel, car_acc;
    double car_yaw;
    obj.target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

    Eigen::Vector3d tailV;

    Eigen::MatrixXd tailS(3, 4);
    tailS.col(0) = car_pos + tail_q_v_ * obj.robot_l_;
    tailS.col(1) = tailV;
    tailS.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
    tailS.col(3).setZero();"""

vis_block_new = """    Eigen::Vector3d car_pos, car_vel, car_acc;
    double car_yaw;
    obj.target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

    Eigen::Vector3d dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y;
    evalDynamicTarget(car_vel, car_yaw, obj.perching_axis_, obj.perching_theta_, obj.v_plus_, dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y);
    Eigen::Vector3d tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

    Eigen::MatrixXd tailS(3, 4);
    tailS.col(0) = car_pos + dyn_tail_q_v * obj.robot_l_;
    tailS.col(1) = tailV;
    tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
    tailS.col(3).setZero();"""
cc_text = cc_text.replace(vis_block_old, vis_block_new)

# Patch generate_traj (bvp init loop)
bvp_old = """      target_state_func_(T_bvp, car_pos, car_vel, car_acc, car_yaw);
      bvp_f.col(0) = car_pos;
      bvp_f.col(1) = car_vel;
      bvp_f.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
      bvp_f.col(3).setZero();"""

bvp_new = """      target_state_func_(T_bvp, car_pos, car_vel, car_acc, car_yaw);
      Eigen::Vector3d dyn_tail_q_v;
      evalDynamicTargetOrientation(car_yaw, perching_axis_, perching_theta_, dyn_tail_q_v);
      bvp_f.col(0) = car_pos;
      bvp_f.col(1) = car_vel;
      bvp_f.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
      bvp_f.col(3).setZero();"""
cc_text = cc_text.replace(bvp_old, bvp_new)

# Patch getOptimalTrajectory block
opt_block_old = """  target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

  Eigen::Vector3d tailV;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_pos + tail_q_v_ * robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
  tailS.col(3).setZero();"""

opt_block_new = """  target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

  Eigen::Vector3d dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y;
  evalDynamicTarget(car_vel, car_yaw, perching_axis_, perching_theta_, v_plus_, dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y);
  Eigen::Vector3d tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_pos + dyn_tail_q_v * robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
  tailS.col(3).setZero();"""
cc_text = cc_text.replace(opt_block_old, opt_block_new)

# In addTimeIntPenalty we need to evaluate tail_q_v at dur2now.
timepen_old = """      target_state_func_(dur2now, car_p, car_vel, car_a, car_yaw);"""
timepen_new = """      target_state_func_(dur2now, car_p, car_vel, car_a, car_yaw);
      Eigen::Vector3d t_tail_q_v;
      evalDynamicTargetOrientation(car_yaw, perching_axis_, perching_theta_, t_tail_q_v);"""
cc_text = cc_text.replace(timepen_old, timepen_new)

# And replace calls inside addTimeIntPenalty
cc_text = cc_text.replace(
    "if (grad_cost_perching_collision(pos, acc, car_p,",
    "if (grad_cost_perching_collision(t_tail_q_v, pos, acc, car_p,"
)
cc_text = cc_text.replace(
    "if (grad_cost_floor(pos, grad_tmp, cost_tmp)) {",
    "if (grad_cost_floor(t_tail_q_v, pos, grad_tmp, cost_tmp)) {"
)

# Also fix the global usage!
cc_text = cc_text.replace("tail_q_v_", "tail_q_v")

with open(TRAJOPT_CC, "w") as f:
    f.write(cc_text)

