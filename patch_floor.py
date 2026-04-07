import re

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/traj_opt/include/traj_opt/traj_opt.h", "r") as f:
    text = f.read()

text = text.replace(
"""  bool grad_cost_floor(const Eigen::Vector3d& p,
                       Eigen::Vector3d& gradp,
                       double& costp);""",
"""  bool grad_cost_floor(const Eigen::Vector3d& p,
                       const Eigen::Vector3d& car_p,
                       Eigen::Vector3d& gradp,
                       Eigen::Vector3d& grad_car_p,
                       double& costp);"""
)

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/traj_opt/include/traj_opt/traj_opt.h", "w") as f:
    f.write(text)

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/traj_opt/src/traj_opt_perching.cc", "r") as f:
    text = f.read()

text = text.replace(
"""bool TrajOpt::grad_cost_floor(const Eigen::Vector3d& p,
                              Eigen::Vector3d& gradp,
                              double& costp) {
  static double z_floor = 0.4;
  double pen = z_floor - p.z();
  
  if (pen > 0) {
    double grad = 0;
    costp = smoothedL1(pen, grad);
    costp *= rhoP_;
    gradp.setZero();
    gradp.z() = -rhoP_ * grad;
    return true;
  } else {
    return false;
  }
}""",
"""bool TrajOpt::grad_cost_floor(const Eigen::Vector3d& p,
                              const Eigen::Vector3d& car_p,
                              Eigen::Vector3d& gradp,
                              Eigen::Vector3d& grad_car_p,
                              double& costp) {
  static double z_floor = 0.4;
  static double R_hover = 0.3;
  static double slope = 2.0;

  double dist_xy = (p.head<2>() - car_p.head<2>()).norm();
  double z_req = z_floor;
  
  if (dist_xy > R_hover) {
    z_req += slope * (dist_xy - R_hover);
  }
  
  double pen = z_req - p.z();
  
  if (pen > 0) {
    double grad = 0;
    costp = smoothedL1(pen, grad);
    costp *= rhoP_;
    gradp.setZero();
    grad_car_p.setZero();
    
    gradp.z() = -rhoP_ * grad;
    
    if (dist_xy > R_hover) {
      Eigen::Vector2d dir = (p.head<2>() - car_p.head<2>()) / dist_xy;
      Eigen::Vector2d g_xy = rhoP_ * grad * slope * dir;
      gradp.head<2>() = g_xy;
      grad_car_p.head<2>() = -g_xy;
    }
    
    return true;
  } else {
    return false;
  }
}"""
)

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/traj_opt/src/traj_opt_perching.cc", "w") as f:
    f.write(text)

