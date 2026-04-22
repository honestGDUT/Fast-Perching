import os
TRAJOPT_H = "src/traj_opt/include/traj_opt/traj_opt.h"
TRAJOPT_CC = "src/traj_opt/src/traj_opt_perching.cc"

with open(TRAJOPT_CC, "r") as f:
    text = f.read()

with open(TRAJOPT_H, "r") as f:
    h_text = f.read()

# 1. earlyExit uses tail_q_v at line 380:
# Let's find earlyExit
early_exit_old = """    Eigen::Vector3d tailV;

    Eigen::MatrixXd tailS(3, 4);
    tailS.col(0) = car_pos + tail_q_v * obj.robot_l_;"""

early_exit_new = """    Eigen::Vector3d dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y;
    evalDynamicTarget(car_vel, car_yaw, obj.perching_axis_, obj.perching_theta_, obj.v_plus_, dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y);
    Eigen::Vector3d tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

    Eigen::MatrixXd tailS(3, 4);
    tailS.col(0) = car_pos + dyn_tail_q_v * obj.robot_l_;"""
text = text.replace(early_exit_old, early_exit_new)
text = text.replace("tailS.col(2) = forward_thrust(tail_f) * tail_q_v + g_;", "tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;")


# 2. generate_traj uses tail_q_v at 611 (which I missed):
gen_old = """  target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

  Eigen::Vector3d tailV;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_pos + tail_q_v * robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * tail_q_v + g_;
  tailS.col(3).setZero();"""

gen_new = """  target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

  Eigen::Vector3d dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y;
  evalDynamicTarget(car_vel, car_yaw, perching_axis_, perching_theta_, v_plus_, dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y);
  Eigen::Vector3d tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_pos + dyn_tail_q_v * robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
  tailS.col(3).setZero();"""
text = text.replace(gen_old, gen_new)

# 3. check_collilsion at 1486
# Replace declaration and definition
h_text = h_text.replace("bool check_collilsion(const Eigen::Vector3d& pos,", "bool check_collilsion(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& pos,")
text = text.replace("bool TrajOpt::check_collilsion(const Eigen::Vector3d& pos,", "bool TrajOpt::check_collilsion(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& pos,")

# Also, where is `check_collilsion` called?
# In `TrajOpt::checkTrajCollision`. We should pass `dyn_tail_q_v`.
# Let's verify if `checkTrajCollision` calls it.
# Instead of dealing with calls dynamically, I can just dynamically evaluate tail_q_v inside check_collilsion! Wait, that's expensive.
# But it takes `car_p`. Wait, `check_collilsion` in fact is a small function.
with open(TRAJOPT_H, "w") as f:
    f.write(h_text)
with open(TRAJOPT_CC, "w") as f:
    f.write(text)

