import re
with open("src/traj_opt/src/traj_opt_perching.cc", "r") as f:
    text = f.read()

# earlyExit fix
text = re.sub(
    r"""    Eigen::Vector3d tailV;\s*Eigen::MatrixXd tailS\(3, 4\);\s*tailS\.col\(0\) = car_pos \+ tail_q_v \* obj\.robot_l_;\s*tailS\.col\(1\) = tailV;\s*tailS\.col\(2\) = forward_thrust\(tail_f\) \* dyn_tail_q_v \+ g_;""",
    r"""    Eigen::Vector3d dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y;
    evalDynamicTarget(car_vel, car_yaw, obj.perching_axis_, obj.perching_theta_, obj.v_plus_, dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y);
    Eigen::Vector3d tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

    Eigen::MatrixXd tailS(3, 4);
    tailS.col(0) = car_pos + dyn_tail_q_v * obj.robot_l_;
    tailS.col(1) = tailV;
    tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;""",
    text
)

# generate_traj fix
text = re.sub(
    r"""  Eigen::Vector3d tailV;\s*Eigen::MatrixXd tailS\(3, 4\);\s*tailS\.col\(0\) = car_pos \+ tail_q_v \* robot_l_;\s*tailS\.col\(1\) = tailV;\s*tailS\.col\(2\) = forward_thrust\(tail_f\) \* dyn_tail_q_v \+ g_;""",
    r"""  Eigen::Vector3d dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y;
  evalDynamicTarget(car_vel, car_yaw, perching_axis_, perching_theta_, v_plus_, dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y);
  Eigen::Vector3d tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_pos + dyn_tail_q_v * robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;""",
    text
)

with open("src/traj_opt/src/traj_opt_perching.cc", "w") as f:
    f.write(text)

