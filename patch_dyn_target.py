import re

with open("src/traj_opt/src/traj_opt_perching.cc", "r") as f:
    text = f.read()

obj_old1 = """  Eigen::Vector3d car_pos, car_vel, car_acc;
  double car_yaw;
  obj.target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

  Eigen::Vector3d tailV, grad_tailV;
  forwardTailV(vt, tailV);

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_pos + tail_q_v_ * obj.robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
  tailS.col(3).setZero();"""

obj_new1 = """  Eigen::Vector3d car_pos, car_vel, car_acc;
  double car_yaw;
  obj.target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

  Eigen::Vector3d dyn_tail_q_v, dyn_v_t_x, dyn_v_t_y;
  Eigen::Quaterniond target_q(Eigen::AngleAxisd(car_yaw, Eigen::Vector3d::UnitZ()));
  Eigen::Vector3d axis = obj.perching_axis_.normalized();
  double theta = obj.perching_theta_ * 0.5;
  Eigen::Quaterniond land_q = target_q * Eigen::Quaterniond(cos(theta), axis.x()*sin(theta), axis.y()*sin(theta), axis.z()*sin(theta));
  q2v(land_q, dyn_tail_q_v);
  
  Eigen::Vector3d dyn_land_v = car_vel - dyn_tail_q_v * obj.v_plus_;
  
  dyn_v_t_x = dyn_tail_q_v.cross(Eigen::Vector3d(0, 0, 1));
  if (dyn_v_t_x.squaredNorm() == 0) {
      dyn_v_t_x = dyn_tail_q_v.cross(Eigen::Vector3d(0, 1, 0));
  }
  dyn_v_t_x.normalize();
  dyn_v_t_y = dyn_tail_q_v.cross(dyn_v_t_x);
  dyn_v_t_y.normalize();

  Eigen::Vector3d tailV, grad_tailV;
  tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_pos + dyn_tail_q_v * obj.robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
  tailS.col(3).setZero();"""

obj_old2 = """  obj.mincoOpt_.gdT += obj.mincoOpt_.gdTail.col(0).dot(obj.N_ * car_vel);
  grad_tailV = obj.mincoOpt_.gdTail.col(1);
  double grad_thrust = obj.mincoOpt_.gdTail.col(2).dot(tail_q_v_);
  addLayerThrust(tail_f, grad_thrust, grad_f);

  if (obj.rhoVt_ > -1) {
    grad_vt.x() = grad_tailV.dot(v_t_x_);
    grad_vt.y() = grad_tailV.dot(v_t_y_);"""

obj_new2 = """  double epsT = 1e-5;
  Eigen::Vector3d p2, v2, a2;
  double y2;
  obj.target_state_func_(T + epsT, p2, v2, a2, y2);
  Eigen::Quaterniond target_q2(Eigen::AngleAxisd(y2, Eigen::Vector3d::UnitZ()));
  Eigen::Quaterniond land_q2 = target_q2 * Eigen::Quaterniond(cos(theta), axis.x()*sin(theta), axis.y()*sin(theta), axis.z()*sin(theta));
  Eigen::Vector3d dyn_tail_q_v2;
  q2v(land_q2, dyn_tail_q_v2);
  Eigen::Vector3d dyn_land_v2 = v2 - dyn_tail_q_v2 * obj.v_plus_;
  Eigen::Vector3d dyn_v_t_x2 = dyn_tail_q_v2.cross(Eigen::Vector3d(0, 0, 1));
  if (dyn_v_t_x2.squaredNorm() == 0) dyn_v_t_x2 = dyn_tail_q_v2.cross(Eigen::Vector3d(0, 1, 0));
  dyn_v_t_x2.normalize();
  Eigen::Vector3d dyn_v_t_y2 = dyn_tail_q_v2.cross(dyn_v_t_x2);
  dyn_v_t_y2.normalize();
  Eigen::Vector3d tailV2 = dyn_land_v2 + vt.x() * dyn_v_t_x2 + vt.y() * dyn_v_t_y2;

  Eigen::Vector3d dP_dT = (p2 + dyn_tail_q_v2 * obj.robot_l_ - tailS.col(0)) / epsT;
  Eigen::Vector3d dV_dT = (tailV2 - tailV) / epsT;
  Eigen::Vector3d dA_dT = ((forward_thrust(tail_f) * dyn_tail_q_v2 + g_) - tailS.col(2)) / epsT;

  obj.mincoOpt_.gdT += obj.mincoOpt_.gdTail.col(0).dot(dP_dT * obj.N_);
  obj.mincoOpt_.gdT += obj.mincoOpt_.gdTail.col(1).dot(dV_dT * obj.N_);
  obj.mincoOpt_.gdT += obj.mincoOpt_.gdTail.col(2).dot(dA_dT * obj.N_);

  grad_tailV = obj.mincoOpt_.gdTail.col(1);
  double grad_thrust = obj.mincoOpt_.gdTail.col(2).dot(dyn_tail_q_v);
  addLayerThrust(tail_f, grad_thrust, grad_f);

  if (obj.rhoVt_ > -1) {
    grad_vt.x() = grad_tailV.dot(dyn_v_t_x);
    grad_vt.y() = grad_tailV.dot(dyn_v_t_y);"""

import sys
if obj_old1 in text:
    print("Found obj_old1")
else:
    print("NOT FOUND obj_old1")
if obj_old2 in text:
    print("Found obj_old2")
else:
    print("NOT FOUND obj_old2")

text = text.replace(obj_old1, obj_new1)
text = text.replace(obj_old2, obj_new2)

with open("src/traj_opt/src/traj_opt_perching.cc", "w") as f:
    f.write(text)

