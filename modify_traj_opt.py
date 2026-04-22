import re

with open("src/traj_opt/src/traj_opt_perching.cc", "r") as f:
    text = f.read()

# Replace block in objectiveFunc
old_obj_block = """  double dT = expC2(t);
  Eigen::Vector3d tailV, grad_tailV;
  forwardTailV(vt, tailV);

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_p_ + car_v_ * obj.N_ * dT + tail_q_v_ * obj.robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
  tailS.col(3).setZero();"""

new_obj_block = """  double dT = expC2(t);
  
  Eigen::Vector3d dyn_car_p, dyn_car_v, dyn_car_a;
  double dyn_yaw;
  obj.target_state_func_(obj.N_ * dT, dyn_car_p, dyn_car_v, dyn_car_a, dyn_yaw);

  Eigen::Quaterniond target_q(Eigen::AngleAxisd(dyn_yaw, Eigen::Vector3d::UnitZ()));
  Eigen::Vector3d axis = obj.perching_axis_.normalized();
  double theta = obj.perching_theta_ * 0.5;
  Eigen::Quaterniond land_q = target_q * Eigen::Quaterniond(cos(theta), axis.x()*sin(theta), axis.y()*sin(theta), axis.z()*sin(theta));
  
  Eigen::Vector3d dyn_tail_q_v;
  q2v(land_q, dyn_tail_q_v);

  Eigen::Vector3d dyn_land_v = dyn_car_v - dyn_tail_q_v * obj.v_plus_;

  Eigen::Vector3d dyn_v_t_x = dyn_tail_q_v.cross(Eigen::Vector3d(0, 0, 1));
  if (dyn_v_t_x.squaredNorm() == 0) dyn_v_t_x = dyn_tail_q_v.cross(Eigen::Vector3d(0, 1, 0));
  dyn_v_t_x.normalize();
  Eigen::Vector3d dyn_v_t_y = dyn_tail_q_v.cross(dyn_v_t_x);
  dyn_v_t_y.normalize();

  Eigen::Vector3d tailV, grad_tailV;
  tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = dyn_car_p + dyn_tail_q_v * obj.robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
  tailS.col(3).setZero();"""

# Replace block in objectiveFunc bottom
old_gdT_block = """  obj.mincoOpt_.gdT += obj.mincoOpt_.gdTail.col(0).dot(obj.N_ * car_v_);
  grad_tailV = obj.mincoOpt_.gdTail.col(1);
  double grad_thrust = obj.mincoOpt_.gdTail.col(2).dot(tail_q_v_);
  addLayerThrust(tail_f, grad_thrust, grad_f);

  if (obj.rhoVt_ > -1) {
    grad_vt.x() = grad_tailV.dot(v_t_x_);
    grad_vt.y() = grad_tailV.dot(v_t_y_);"""

new_gdT_block = """  double epsT = 1e-5;
  Eigen::Vector3d p2, v2, a2;
  double y2;
  obj.target_state_func_(obj.N_ * dT + epsT, p2, v2, a2, y2);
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

text = text.replace(old_obj_block, new_obj_block)
text = text.replace(old_gdT_block, new_gdT_block)

# And in generate_traj, we still need to initialize BVP bounds using target_state_func
old_bvp_block = """  thrust_middle_ = (thrust_max_ + thrust_min_) / 2;
  thrust_half_ = (thrust_max_ - thrust_min_) / 2;

  land_v_ = car_v - tail_q_v_ * v_plus_;
  // std::cout << "tail_q_v_: " << tail_q_v_.transpose() << std::endl;

  v_t_x_ = tail_q_v_.cross(Eigen::Vector3d(0, 0, 1));
  if (v_t_x_.squaredNorm() == 0) {
    v_t_x_ = tail_q_v_.cross(Eigen::Vector3d(0, 1, 0));
  }
  v_t_x_.normalize();
  v_t_y_ = tail_q_v_.cross(v_t_x_);
  v_t_y_.normalize();

  vt.setConstant(0.0);

  // NOTE set boundary conditions
  initS_ = iniState;

  // set initial guess with obvp minimum jerk + rhoT
  mincoOpt_.reset(N_);

  tail_f = 0;

  bool opt_once = initial_guess_ && t_replan > 0 && t_replan < init_traj_.getTotalDuration();
  if (opt_once) {
    double init_T = init_traj_.getTotalDuration() - t_replan;
    t = logC2(init_T / N_);
    for (int i = 1; i < N_; ++i) {
      double tt0 = (i * 1.0 / N_) * init_T;
      P.col(i - 1) = init_traj_.getPos(tt0 + t_replan);
    }
    tail_f = init_tail_f_;
    vt = init_vt_;
  } else {
    Eigen::MatrixXd bvp_i = initS_;
    Eigen::MatrixXd bvp_f(3, 4);
    bvp_f.col(0) = car_p_;
    bvp_f.col(1) = car_v_;
    bvp_f.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
    bvp_f.col(3).setZero();
    double T_bvp = (bvp_f.col(0) - bvp_i.col(0)).norm() / vmax_;
    CoefficientMat coeffMat;
    double max_omega = 0;
    do {
      T_bvp += 1.0;
      bvp_f.col(0) = car_p_ + car_v_ * T_bvp;
      bvp(T_bvp, bvp_i, bvp_f, coeffMat);
      std::vector<double> durs{T_bvp};
      std::vector<CoefficientMat> coeffs{coeffMat};
      Trajectory traj(durs, coeffs);
      max_omega = getMaxOmega(traj);
    } while (max_omega > 1.5 * omega_max_);"""

new_bvp_block = """  thrust_middle_ = (thrust_max_ + thrust_min_) / 2;
  thrust_half_ = (thrust_max_ - thrust_min_) / 2;

  vt.setConstant(0.0);

  // NOTE set boundary conditions
  initS_ = iniState;

  // set initial guess with obvp minimum jerk + rhoT
  mincoOpt_.reset(N_);

  tail_f = 0;

  bool opt_once = initial_guess_ && t_replan > 0 && t_replan < init_traj_.getTotalDuration();
  if (opt_once) {
    double init_T = init_traj_.getTotalDuration() - t_replan;
    t = logC2(init_T / N_);
    for (int i = 1; i < N_; ++i) {
      double tt0 = (i * 1.0 / N_) * init_T;
      P.col(i - 1) = init_traj_.getPos(tt0 + t_replan);
    }
    tail_f = init_tail_f_;
    vt = init_vt_;
  } else {
    // Basic initialization for T_bvp roughly using starting distance
    Eigen::Vector3d p0, v0, a0; double yaw0;
    target_state_func_(0.0, p0, v0, a0, yaw0);
    double T_bvp = (p0 - initS_.col(0)).norm() / vmax_;
    
    Eigen::MatrixXd bvp_i = initS_;
    Eigen::MatrixXd bvp_f(3, 4);
    
    CoefficientMat coeffMat;
    double max_omega = 0;
    do {
      T_bvp += 1.0;
      
      Eigen::Vector3d pt, vt2, at; double yawt;
      target_state_func_(T_bvp, pt, vt2, at, yawt);
      
      Eigen::Quaterniond target_q_t(Eigen::AngleAxisd(yawt, Eigen::Vector3d::UnitZ()));
      Eigen::Vector3d axis_t = perching_axis_.normalized();
      double theta_t = perching_theta_ * 0.5;
      Eigen::Quaterniond land_q_t = target_q_t * Eigen::Quaterniond(cos(theta_t), axis_t.x()*sin(theta_t), axis_t.y()*sin(theta_t), axis_t.z()*sin(theta_t));
      
      Eigen::Vector3d tail_q_v_t;
      q2v(land_q_t, tail_q_v_t);
      
      bvp_f.col(0) = pt + tail_q_v_t * robot_l_;
      bvp_f.col(1) = vt2 - tail_q_v_t * v_plus_;
      bvp_f.col(2) = forward_thrust(tail_f) * tail_q_v_t + g_;
      bvp_f.col(3).setZero();
      
      bvp(T_bvp, bvp_i, bvp_f, coeffMat);
      std::vector<double> durs{T_bvp};
      std::vector<CoefficientMat> coeffs{coeffMat};
      Trajectory traj(durs, coeffs);
      max_omega = getMaxOmega(traj);
    } while (max_omega > 1.5 * omega_max_);"""

text = text.replace(old_bvp_block, new_bvp_block)

# also remove the old `q2v(land_q, tail_q_v_);` that was right before thrust_middle_ = ... because land_q is no longer passed as a single variable
old_q2v_part = """  //           << land_q.y() << ","
  //           << land_q.z() << "," << std::endl;
  q2v(land_q, tail_q_v_);
  thrust_middle_ = (thrust_max_ + thrust_min_) / 2;"""

new_q2v_part = """  //           << land_q.y() << ","
  //           << land_q.z() << "," << std::endl;
  thrust_middle_ = (thrust_max_ + thrust_min_) / 2;"""

text = text.replace(old_q2v_part, new_q2v_part)

# Also remove car_p_ = car_p and car_v_ = car_v since they are not passed anymore
old_generate_start = """  x_ = new double[dim_t_ + 3 * dim_p_ + 1 + 2];  // 1: tail thrust; 2: tail vt
  double& t = x_[0];
  Eigen::Map<Eigen::MatrixXd> P(x_ + dim_t_, 3, dim_p_);
  double& tail_f = x_[dim_t_ + 3 * dim_p_];
  Eigen::Map<Eigen::Vector2d> vt(x_ + dim_t_ + 3 * dim_p_ + 1);
  car_p_ = car_p;
  car_v_ = car_v;
  // std::cout << "land_q: \"""

new_generate_start = """  x_ = new double[dim_t_ + 3 * dim_p_ + 1 + 2];  // 1: tail thrust; 2: tail vt
  double& t = x_[0];
  Eigen::Map<Eigen::MatrixXd> P(x_ + dim_t_, 3, dim_p_);
  double& tail_f = x_[dim_t_ + 3 * dim_p_];
  Eigen::Map<Eigen::Vector2d> vt(x_ + dim_t_ + 3 * dim_p_ + 1);
  // std::cout << "land_q: \"""

text = text.replace(old_generate_start, new_generate_start)

with open("src/traj_opt/src/traj_opt_perching.cc", "w") as f:
    f.write(text)

