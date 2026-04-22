#include <traj_opt/traj_opt.h>

#include <traj_opt/lbfgs_raw.hpp>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <visualization_msgs/Marker.h>

namespace traj_opt {

// ---------------- debug helpers (pinpoint ret:-1004) ----------------
static inline bool finite3(const Eigen::Vector3d& v) {
  return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

static inline bool finite2(const Eigen::Vector2d& v) {
  return std::isfinite(v.x()) && std::isfinite(v.y());
}

static inline void dbgPrintOncePerSecPerception(const std::string& tag,
                                                const Eigen::Vector3d& pos,
                                                const Eigen::Vector3d& acc,
                                                const Eigen::Vector3d& car_p,
                                                const double d2,
                                                const double gate,
                                                const double Fp,
                                                const Eigen::Vector3d& Qc,
                                                const double u_c,
                                                const double v_c,
                                                const double thrust_norm) {
  static ros::Time last(0);
  const ros::Time now = ros::Time::now();
  if ((now - last).toSec() < 1.0) {
    return;
  }
  last = now;
  ROS_WARN_STREAM("[perception-debug] " << tag
                                  << " pos=" << pos.transpose()
                                  << " car_p=" << car_p.transpose()
                                  << " acc=" << acc.transpose()
                                  << " d2=" << d2
                                  << " gate=" << gate
                                  << " Fp=" << Fp
                                  << " Qc=" << Qc.transpose()
                                  << " u_c=" << u_c
                                  << " v_c=" << v_c
                                  << " thrust_norm=" << thrust_norm);
}


static Eigen::Vector3d g_(0, 0, -9.8);


static Trajectory init_traj_;
static double init_tail_f_;
static Eigen::Vector2d init_vt_;
static bool initial_guess_ = false;

static double thrust_middle_, thrust_half_;

static double tictoc_innerloop_;
static double tictoc_integral_;

static int iter_times_;

static bool q2v(const Eigen::Quaterniond& q,
                Eigen::Vector3d& v) {
  Eigen::MatrixXd R = q.toRotationMatrix();
  v = R.col(2);
  return true;
}
static Eigen::Vector3d f_N(const Eigen::Vector3d& x) {
  return x.normalized();
}
static Eigen::MatrixXd f_DN(const Eigen::Vector3d& x) {
  double x_norm_2 = x.squaredNorm();
  return (Eigen::MatrixXd::Identity(3, 3) - x * x.transpose() / x_norm_2) / sqrt(x_norm_2);
}
static Eigen::MatrixXd f_D2N(const Eigen::Vector3d& x, const Eigen::Vector3d& y) {
  double x_norm_2 = x.squaredNorm();
  double x_norm_3 = x_norm_2 * x.norm();
  Eigen::MatrixXd A = (3 * x * x.transpose() / x_norm_2 - Eigen::MatrixXd::Identity(3, 3));
  return (A * y * x.transpose() - x * y.transpose() - x.dot(y) * Eigen::MatrixXd::Identity(3, 3)) / x_norm_3;
}

// SECTION  variables transformation and gradient transmission
static double smoothedL1(const double& x,
                         double& grad) {
  static double mu = 0.01;
  if (x < 0.0) {
    return 0.0;
  } else if (x > mu) {
    grad = 1.0;
    return x - 0.5 * mu;
  } else {
    const double xdmu = x / mu;
    const double sqrxdmu = xdmu * xdmu;
    const double mumxd2 = mu - 0.5 * x;
    grad = sqrxdmu * ((-0.5) * xdmu + 3.0 * mumxd2 / mu);
    return mumxd2 * sqrxdmu * xdmu;
  }
}
static double smoothed01(const double& x,
                         double& grad) {
  static double mu = 0.01;
  static double mu4 = mu * mu * mu * mu;
  static double mu4_1 = 1.0 / mu4;
  if (x < -mu) {
    grad = 0;
    return 0;
  } else if (x < 0) {
    double y = x + mu;
    double y2 = y * y;
    grad = y2 * (mu - 2 * x) * mu4_1;
    return 0.5 * y2 * y * (mu - x) * mu4_1;
  } else if (x < mu) {
    double y = x - mu;
    double y2 = y * y;
    grad = y2 * (mu + 2 * x) * mu4_1;
    return 0.5 * y2 * y * (mu + x) * mu4_1 + 1;
  } else {
    grad = 0;
    return 1;
  }
}

static double expC2(double t) {
  return t > 0.0 ? ((0.5 * t + 1.0) * t + 1.0)
                 : 1.0 / ((0.5 * t - 1.0) * t + 1.0);
}
static double logC2(double T) {
  return T > 1.0 ? (sqrt(2.0 * T - 1.0) - 1.0) : (1.0 - sqrt(2.0 / T - 1.0));
}
static inline double gdT2t(double t) {
  if (t > 0) {
    return t + 1.0;
  } else {
    double denSqrt = (0.5 * t - 1.0) * t + 1.0;
    return (1.0 - t) / (denSqrt * denSqrt);
  }
}

static double forward_thrust(const double& f) {
  return thrust_half_ * sin(f) + thrust_middle_;
  // return f;
}

static void finiteDiffCheckPerception(TrajOpt& obj,
                                      const Eigen::Vector3d& pos,
                                      const Eigen::Vector3d& acc,
                                      const Eigen::Vector3d& car_p) {
  double rhoPerception = 0.0;
  {
    std::lock_guard<std::mutex> lk(obj.tuning_mtx_);
    rhoPerception = obj.rhoPerception_;
  }
  if (!obj.use_perception_ || rhoPerception <= 0.0) {
    return;
  }
  // Only run occasionally to keep runtime low
  static int cnt = 0;
  if ((cnt++ % 200) != 0) {
    return;
  }

  Eigen::Vector3d gp, ga, gc;
  double c0;
  obj.grad_cost_perception(pos, acc, car_p, gp, ga, gc, c0);

  const double eps = 1e-4;
  Eigen::Vector3d fd_gp;
  for (int k = 0; k < 3; ++k) {
    Eigen::Vector3d p1 = pos;
    Eigen::Vector3d p2 = pos;
    p1(k) += eps;
    p2(k) -= eps;
    Eigen::Vector3d tmp1, tmp2, tmp3;
    double c1 = 0.0, c2 = 0.0;
    obj.grad_cost_perception(p1, acc, car_p, tmp1, tmp2, tmp3, c1);
    obj.grad_cost_perception(p2, acc, car_p, tmp1, tmp2, tmp3, c2);
    fd_gp(k) = (c1 - c2) / (2.0 * eps);
  }

  if ((fd_gp - gp).norm() > 1e-2 * (1.0 + fd_gp.norm())) {
    std::cout << "[perception fd-check] mismatch: fd=" << fd_gp.transpose()
              << " anal=" << gp.transpose() << std::endl;
  }
}
static void addLayerThrust(const double& f,
                           const double& grad_thrust,
                           double& grad_f) {
  grad_f = thrust_half_ * cos(f) * grad_thrust;
  // grad_f = grad_thrust;
}
static inline void evalDynamicTarget(const Eigen::Vector3d& car_vel, double car_yaw, 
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



// !SECTION variables transformation and gradient transmission

// SECTION object function
static inline double objectiveFunc(void* ptrObj,
                                   const double* x,
                                   double* grad,
                                   const int n) {
  // std::cout << "damn" << std::endl;
  iter_times_++;
  TrajOpt& obj = *(TrajOpt*)ptrObj;
  const double& t = x[0];
  double& gradt = grad[0];
  Eigen::Map<const Eigen::MatrixXd> P(x + obj.dim_t_, 3, obj.dim_p_);
  Eigen::Map<Eigen::MatrixXd> gradP(grad + obj.dim_t_, 3, obj.dim_p_);
  const double& tail_f = x[obj.dim_t_ + obj.dim_p_ * 3];
  double& grad_f = grad[obj.dim_t_ + obj.dim_p_ * 3];
  Eigen::Map<const Eigen::Vector2d> vt(x + obj.dim_t_ + 3 * obj.dim_p_ + 1);
  Eigen::Map<Eigen::Vector2d> grad_vt(grad + obj.dim_t_ + 3 * obj.dim_p_ + 1);

  double dT = expC2(t);
  double T = obj.N_ * dT;
  Eigen::Vector3d car_pos, car_vel, car_acc;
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
  tailS.col(3).setZero();

  auto tic = std::chrono::steady_clock::now();
  obj.mincoOpt_.generate(obj.initS_, tailS, P, dT);

  double cost = obj.mincoOpt_.getTrajSnapCost();
  obj.mincoOpt_.calGrads_CT();

  auto toc = std::chrono::steady_clock::now();
  tictoc_innerloop_ += (toc - tic).count();
  // double cost_with_only_energy = cost;
  // std::cout << "cost of energy: " << cost_with_only_energy << std::endl;

  tic = std::chrono::steady_clock::now();
  obj.addTimeIntPenalty(cost);
  toc = std::chrono::steady_clock::now();
  tictoc_integral_ += (toc - tic).count();

  // If rhoPerception is tuned to <=0 at runtime, disable perception visualization.
  {
    double rhoPerception = 0.0;
    std::lock_guard<std::mutex> lk(obj.tuning_mtx_);
    rhoPerception = obj.rhoPerception_;
    if (!obj.use_perception_ || rhoPerception <= 0.0) {
      obj.vis_perception_ = false;
    }
  }

  tic = std::chrono::steady_clock::now();
  obj.mincoOpt_.calGrads_PT();
  toc = std::chrono::steady_clock::now();
  tictoc_innerloop_ += (toc - tic).count();
  // std::cout << "cost of penalty: " << cost - cost_with_only_energy << std::endl;

  double epsT = 1e-5;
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
    grad_vt.y() = grad_tailV.dot(dyn_v_t_y);
    double vt_sqr = vt.squaredNorm();
    cost += obj.rhoVt_ * vt_sqr;
    grad_vt += obj.rhoVt_ * 2 * vt;
  }

  obj.mincoOpt_.gdT += obj.rhoT_;
  cost += obj.rhoT_ * dT;
  gradt = obj.mincoOpt_.gdT * gdT2t(t);

  gradP = obj.mincoOpt_.gdP;

  return cost;
}
// !SECTION object function
static inline int earlyExit(void* ptrObj,
                            const double* x,
                            const double* grad,
                            const double fx,
                            const double xnorm,
                            const double gnorm,
                            const double step,
                            int n,
                            int k,
                            int ls) {
  TrajOpt& obj = *(TrajOpt*)ptrObj;
  if (obj.pause_debug_) {
    const double& t = x[0];
    Eigen::Map<const Eigen::MatrixXd> P(x + obj.dim_t_, 3, obj.dim_p_);
    const double& tail_f = x[obj.dim_t_ + obj.dim_p_ * 3];
    Eigen::Map<const Eigen::Vector2d> vt(x + obj.dim_t_ + 3 * obj.dim_p_ + 1);

    double dT = expC2(t);
    double T = obj.N_ * dT;
    Eigen::Vector3d car_pos, car_vel, car_acc;
    double car_yaw;
    obj.target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

    Eigen::Vector3d dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y;
    evalDynamicTarget(car_vel, car_yaw, obj.perching_axis_, obj.perching_theta_, obj.v_plus_, dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y);
    Eigen::Vector3d tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

    Eigen::MatrixXd tailS(3, 4);
    tailS.col(0) = car_pos + dyn_tail_q_v * obj.robot_l_;
    tailS.col(1) = tailV;
    tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
    tailS.col(3).setZero();

    obj.mincoOpt_.generate(obj.initS_, tailS, P, dT);
    auto traj = obj.mincoOpt_.getTraj();
    obj.visPtr_->visualize_traj(traj, "debug_traj");
    std::vector<Eigen::Vector3d> int_waypts;
    for (const auto& piece : traj) {
      const auto& dur = piece.getDuration();
      for (int i = 0; i < obj.K_; ++i) {
        double t = dur * i / obj.K_;
        int_waypts.push_back(piece.getPos(t));
      }
    }
    obj.visPtr_->visualize_pointcloud(int_waypts, "int_waypts");

    // NOTE pause
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  // return k > 1e3;
  return 0;
}

static void bvp(const double& t,
                const Eigen::MatrixXd i_state,
                const Eigen::MatrixXd f_state,
                CoefficientMat& coeffMat) {
  double t1 = t;
  double t2 = t1 * t1;
  double t3 = t2 * t1;
  double t4 = t2 * t2;
  double t5 = t3 * t2;
  double t6 = t3 * t3;
  double t7 = t4 * t3;
  CoefficientMat boundCond;
  boundCond.leftCols(4) = i_state;
  boundCond.rightCols(4) = f_state;

  coeffMat.col(0) = (boundCond.col(7) / 6.0 + boundCond.col(3) / 6.0) * t3 +
                    (-2.0 * boundCond.col(6) + 2.0 * boundCond.col(2)) * t2 +
                    (10.0 * boundCond.col(5) + 10.0 * boundCond.col(1)) * t1 +
                    (-20.0 * boundCond.col(4) + 20.0 * boundCond.col(0));
  coeffMat.col(1) = (-0.5 * boundCond.col(7) - boundCond.col(3) / 1.5) * t3 +
                    (6.5 * boundCond.col(6) - 7.5 * boundCond.col(2)) * t2 +
                    (-34.0 * boundCond.col(5) - 36.0 * boundCond.col(1)) * t1 +
                    (70.0 * boundCond.col(4) - 70.0 * boundCond.col(0));
  coeffMat.col(2) = (0.5 * boundCond.col(7) + boundCond.col(3)) * t3 +
                    (-7.0 * boundCond.col(6) + 10.0 * boundCond.col(2)) * t2 +
                    (39.0 * boundCond.col(5) + 45.0 * boundCond.col(1)) * t1 +
                    (-84.0 * boundCond.col(4) + 84.0 * boundCond.col(0));
  coeffMat.col(3) = (-boundCond.col(7) / 6.0 - boundCond.col(3) / 1.5) * t3 +
                    (2.5 * boundCond.col(6) - 5.0 * boundCond.col(2)) * t2 +
                    (-15.0 * boundCond.col(5) - 20.0 * boundCond.col(1)) * t1 +
                    (35.0 * boundCond.col(4) - 35.0 * boundCond.col(0));
  coeffMat.col(4) = boundCond.col(3) / 6.0;
  coeffMat.col(5) = boundCond.col(2) / 2.0;
  coeffMat.col(6) = boundCond.col(1);
  coeffMat.col(7) = boundCond.col(0);

  coeffMat.col(0) = coeffMat.col(0) / t7;
  coeffMat.col(1) = coeffMat.col(1) / t6;
  coeffMat.col(2) = coeffMat.col(2) / t5;
  coeffMat.col(3) = coeffMat.col(3) / t4;
}
static double getMaxOmega(Trajectory& traj) {
  double dt = 0.01;
  double max_omega = 0;
  for (double t = 0; t < traj.getTotalDuration(); t += dt) {
    Eigen::Vector3d a = traj.getAcc(t);
    Eigen::Vector3d j = traj.getJer(t);
    Eigen::Vector3d thrust = a - g_;
    Eigen::Vector3d zb_dot = f_DN(thrust) * j;
    double omega12 = zb_dot.norm();
    if (omega12 > max_omega) {
      max_omega = omega12;
    }
  }
  return max_omega;
}

bool TrajOpt::generate_traj(const Eigen::MatrixXd& iniState,
                            const TargetStateFunc& target_state_func,
                            const Eigen::Vector3d& perching_axis,
                            const double& perching_theta,
                            const int& N,
                            Trajectory& traj,
                            const double& t_replan) {
  target_state_func_ = target_state_func;
  perching_axis_ = perching_axis;
  perching_theta_ = perching_theta;
  N_ = N;
  dim_t_ = 1;
  dim_p_ = N_ - 1;
  x_ = new double[dim_t_ + 3 * dim_p_ + 1 + 2];  // 1: tail thrust; 2: tail vt
  double& t = x_[0];
  Eigen::Map<Eigen::MatrixXd> P(x_ + dim_t_, 3, dim_p_);
  double& tail_f = x_[dim_t_ + 3 * dim_p_];
  Eigen::Map<Eigen::Vector2d> vt(x_ + dim_t_ + 3 * dim_p_ + 1);
  
  thrust_middle_ = (thrust_max_ + thrust_min_) / 2;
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
    Eigen::MatrixXd bvp_i = initS_;
    Eigen::MatrixXd bvp_f(3, 4);
    
    Eigen::Vector3d car_pos0, car_vel0, car_acc0;
    double car_yaw0;
    target_state_func_(0.0, car_pos0, car_vel0, car_acc0, car_yaw0);
    double T_bvp = (car_pos0 - bvp_i.col(0)).norm() / vmax_;

    CoefficientMat coeffMat;
    double max_omega = 0;
    do {
      T_bvp += 1.0;
      Eigen::Vector3d car_pos, car_vel, car_acc;
      double car_yaw;
      target_state_func_(T_bvp, car_pos, car_vel, car_acc, car_yaw);
      Eigen::Vector3d dyn_tail_q_v;
      evalDynamicTargetOrientation(car_yaw, perching_axis_, perching_theta_, dyn_tail_q_v);
      bvp_f.col(0) = car_pos;
      bvp_f.col(1) = car_vel;
      bvp_f.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
      bvp_f.col(3).setZero();
      
      bvp(T_bvp, bvp_i, bvp_f, coeffMat);
      std::vector<double> durs{T_bvp};
      std::vector<CoefficientMat> coeffs{coeffMat};
      Trajectory traj(durs, coeffs);
      max_omega = getMaxOmega(traj);
    } while (max_omega > 1.5 * omega_max_);

    {
      std::vector<double> durs{T_bvp};
      std::vector<CoefficientMat> coeffs{coeffMat};
      Trajectory traj(durs, coeffs);
      visPtr_->visualize_traj(traj, "bvp_traj");
    }

    Eigen::VectorXd tt(8);
    tt(7) = 1.0;
    for (int i = 1; i < N_; ++i) {
      double tt0 = (i * 1.0 / N_) * T_bvp;
      for (int j = 6; j >= 0; j -= 1) {
        tt(j) = tt(j + 1) * tt0;
      }
      P.col(i - 1) = coeffMat * tt;
    }
    t = logC2(T_bvp / N_);
  }
  // std::cout << "initial guess >>> t: " << t << std::endl;
  // std::cout << "initial guess >>> tail_f: " << tail_f << std::endl;
  // std::cout << "initial guess >>> vt: " << vt.transpose() << std::endl;

  // NOTE optimization
  lbfgs::lbfgs_parameter_t lbfgs_params;
  lbfgs::lbfgs_load_default_parameters(&lbfgs_params);
  lbfgs_params.mem_size = 32;
  lbfgs_params.past = 3;
  lbfgs_params.g_epsilon = 0.0;
  lbfgs_params.min_step = 1e-16;
  lbfgs_params.delta = 1e-4;
  lbfgs_params.line_search_type = 0;
  double minObjective;

  int opt_ret = 0;

  auto tic = std::chrono::steady_clock::now();
  tictoc_innerloop_ = 0;
  tictoc_integral_ = 0;

  iter_times_ = 0;
  opt_ret = lbfgs::lbfgs_optimize(dim_t_ + 3 * dim_p_ + 1 + 2, x_, &minObjective,
                                  &objectiveFunc, nullptr,
                                  &earlyExit, this, &lbfgs_params);

  auto toc = std::chrono::steady_clock::now();

  std::cout << "\033[32m>ret: " << opt_ret << "\033[0m" << std::endl;

  // std::cout << "innerloop costs: " << tictoc_innerloop_ * 1e-6 << "ms" << std::endl;
  // std::cout << "integral costs: " << tictoc_integral_ * 1e-6 << "ms" << std::endl;
  std::cout << "optmization costs: " << (toc - tic).count() * 1e-6 << "ms" << std::endl;
  std::cout << "--- Trajectory Penalty Costs Impact ---" << std::endl;
  std::cout << " Floor: " << dbg_cost_floor_ << std::endl;
  std::cout << " Velocity: " << dbg_cost_v_ << std::endl;
  std::cout << " Thrust: " << dbg_cost_thrust_ << std::endl;
  std::cout << " Omega: " << dbg_cost_omega_ << std::endl;
  std::cout << " Omega Yaw: " << dbg_cost_omega_yaw_ << std::endl;
  std::cout << " Perception: " << dbg_cost_perception_ << std::endl;
  std::cout << " Perching: " << dbg_cost_perching_ << std::endl;
  std::cout << " Cone Envelope: " << dbg_cost_cone_ << std::endl;
  std::cout << "---------------------------------------" << std::endl;
  // std::cout << "\033[32m>iter times: " << iter_times_ << "\033[0m" << std::endl;
  if (pause_debug_) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
  }
  if (opt_ret < 0) {
    delete[] x_;
    return false;
  }
  double dT = expC2(t);
  double T = N_ * dT;
  Eigen::Vector3d car_pos, car_vel, car_acc;
  double car_yaw;
  target_state_func_(T, car_pos, car_vel, car_acc, car_yaw);

  Eigen::Vector3d dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y;
  evalDynamicTarget(car_vel, car_yaw, perching_axis_, perching_theta_, v_plus_, dyn_tail_q_v, dyn_land_v, dyn_v_t_x, dyn_v_t_y);
  Eigen::Vector3d tailV = dyn_land_v + vt.x() * dyn_v_t_x + vt.y() * dyn_v_t_y;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_pos + dyn_tail_q_v * robot_l_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * dyn_tail_q_v + g_;
  tailS.col(3).setZero();
  // std::cout << "tail thrust: " << forward_thrust(tail_f) << std::endl;
  // std::cout << tailS << std::endl;
  mincoOpt_.generate(initS_, tailS, P, dT);
  traj = mincoOpt_.getTraj();

  std::cout << "tailV: " << tailV.transpose() << std::endl;
  std::cout << "maxOmega: " << getMaxOmega(traj) << std::endl;
  std::cout << "maxThrust: " << traj.getMaxThrust() << std::endl;

  init_traj_ = traj;
  init_tail_f_ = tail_f;
  init_vt_ = vt;
  initial_guess_ = true;
  delete[] x_;
  return true;
}

void TrajOpt::addTimeIntPenalty(double& cost) {
  dbg_cost_floor_ = 0.0;
  dbg_cost_v_ = 0.0;
  dbg_cost_thrust_ = 0.0;
  dbg_cost_omega_ = 0.0;
  dbg_cost_omega_yaw_ = 0.0;
  dbg_cost_perception_ = 0.0;
  dbg_cost_perching_ = 0.0;
  dbg_cost_cone_ = 0.0;
  
  Eigen::Vector3d pos, vel, acc, jer, snp;
  Eigen::Vector3d grad_tmp, grad_tmp2, grad_tmp3, grad_p, grad_v, grad_a, grad_j;
  double cost_tmp, cost_inner;
  Eigen::Matrix<double, 8, 1> beta0, beta1, beta2, beta3, beta4;
  double s1, s2, s3, s4, s5, s6, s7;
  double step, alpha;
  Eigen::Matrix<double, 8, 3> gradViola_c;
  double gradViola_t;
  double omg;

  int innerLoop = K_ + 1;
  step = mincoOpt_.t(1) / K_;

  s1 = 0.0;

  for (int j = 0; j < innerLoop; ++j) {
    s2 = s1 * s1;
    s3 = s2 * s1;
    s4 = s2 * s2;
    s5 = s4 * s1;
    s6 = s4 * s2;
    s7 = s4 * s3;
    beta0 << 1.0, s1, s2, s3, s4, s5, s6, s7;
    beta1 << 0.0, 1.0, 2.0 * s1, 3.0 * s2, 4.0 * s3, 5.0 * s4, 6.0 * s5, 7.0 * s6;
    beta2 << 0.0, 0.0, 2.0, 6.0 * s1, 12.0 * s2, 20.0 * s3, 30.0 * s4, 42.0 * s5;
    beta3 << 0.0, 0.0, 0.0, 6.0, 24.0 * s1, 60.0 * s2, 120.0 * s3, 210.0 * s4;
    beta4 << 0.0, 0.0, 0.0, 0.0, 24.0, 120.0 * s1, 360.0 * s2, 840.0 * s3;
    alpha = 1.0 / K_ * j;
    omg = (j == 0 || j == innerLoop - 1) ? 0.5 : 1.0;

    for (int i = 0; i < N_; ++i) {
      const auto& c = mincoOpt_.c.block<8, 3>(i * 8, 0);

      pos = c.transpose() * beta0;
      vel = c.transpose() * beta1;
      acc = c.transpose() * beta2;
      jer = c.transpose() * beta3;
      snp = c.transpose() * beta4;

      grad_p.setZero();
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
      Eigen::Vector3d car_p, car_vel, car_a;
      double car_yaw;
      target_state_func_(dur2now, car_p, car_vel, car_a, car_yaw);
      Eigen::Vector3d t_tail_q_v;
      evalDynamicTargetOrientation(car_yaw, perching_axis_, perching_theta_, t_tail_q_v);

      double grad_car_t_floor = 0.0;
      if (grad_cost_floor(t_tail_q_v, pos, grad_tmp, cost_tmp)) {
        grad_p += grad_tmp;
        cost_inner += cost_tmp;
        dbg_cost_floor_ += omg * step * cost_tmp;
        dbgCostCheck("floor.cost_tmp", cost_tmp);
      }

      if (grad_cost_v(vel, grad_tmp, cost_tmp)) {
        grad_v += grad_tmp;
        cost_inner += cost_tmp;
        dbg_cost_v_ += omg * step * cost_tmp;
        dbgCostCheck("vel.cost_tmp", cost_tmp);
      }

      if (grad_cost_thrust(acc, grad_tmp, cost_tmp)) {
        grad_a += grad_tmp;
        cost_inner += cost_tmp;
        dbg_cost_thrust_ += omg * step * cost_tmp;
        dbgCostCheck("thrust.cost_tmp", cost_tmp);
      }

      if (grad_cost_omega(acc, jer, grad_tmp, grad_tmp2, cost_tmp)) {
        grad_a += grad_tmp;
        grad_j += grad_tmp2;
        cost_inner += cost_tmp;
        dbg_cost_omega_ += omg * step * cost_tmp;
        dbgCostCheck("omega.cost_tmp", cost_tmp);
      }

      if (grad_cost_omega_yaw(acc, jer, grad_tmp, grad_tmp2, cost_tmp)) {
        grad_a += grad_tmp;
        grad_j += grad_tmp2;
        cost_inner += cost_tmp;
        dbg_cost_omega_yaw_ += omg * step * cost_tmp;
        dbgCostCheck("omega_yaw.cost_tmp", cost_tmp);
      }

      if (use_perception_) {
        if (pause_debug_) {
          finiteDiffCheckPerception(*this, pos, acc, car_p);
        }
        if (grad_cost_perception(pos, acc, car_p,
                                 grad_tmp, grad_tmp2, grad_tmp3,
                                 cost_tmp)) {
          grad_p += grad_tmp;
          grad_a += grad_tmp2;
          cost_inner += cost_tmp;
          dbg_cost_perception_ += omg * step * cost_tmp;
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

        if (grad_cost_perching_collision(t_tail_q_v, pos, acc, car_p,
                                         grad_tmp, grad_tmp2, grad_tmp3,
                                         cost_tmp)) {
          grad_p += grad_tmp;
          grad_a += grad_tmp2;
          cost_inner += cost_tmp;
          dbg_cost_perching_ += omg * step * cost_tmp;
          dbgCostCheck("perching_collision.cost_tmp", cost_tmp);
        }

        if (rhoCone_ > 0.0) {
          Eigen::Vector3d grad_p_cone, grad_car_cone;
          double cost_cone;
          if (grad_cost_glide_cone(t_tail_q_v, pos, car_p, grad_p_cone, grad_car_cone, cost_cone)) {
              grad_p += grad_p_cone;
              cost_inner += cost_cone;
              // accumulate cost for display or debug
              dbg_cost_cone_ += omg * step * cost_cone;
          }
          // grad_tmp3 += grad_car_cone; (only if adding grad_car into trajectory time cost)
        }

        double grad_car_t = grad_tmp3.dot(car_vel) + grad_car_t_floor;      gradViola_c = beta0 * grad_p.transpose();
      gradViola_t = grad_p.transpose() * vel;
      gradViola_c += beta1 * grad_v.transpose();
      gradViola_t += grad_v.transpose() * acc;
      gradViola_c += beta2 * grad_a.transpose();
      gradViola_t += grad_a.transpose() * jer;
      gradViola_c += beta3 * grad_j.transpose();
      gradViola_t += grad_j.transpose() * snp;
      gradViola_t += grad_car_t;

      mincoOpt_.gdC.block<8, 3>(i * 8, 0) += omg * step * gradViola_c;
      mincoOpt_.gdT += omg * (cost_inner / K_ + alpha * step * gradViola_t);
      mincoOpt_.gdT += i * omg * step * grad_car_t;
      cost += omg * step * cost_inner;

      dbgCostCheck("cost_inner", cost_inner);
      dbgCostCheck("cost_total", cost);
    }
    s1 += step;
  }
}

TrajOpt::TrajOpt(ros::NodeHandle& nh) {
  // nh.getParam("N", N_);
  nh.getParam("K", K_);
  // load dynamic paramters
  nh.getParam("vmax", vmax_);
  nh.getParam("amax", amax_);
  nh.getParam("thrust_max", thrust_max_);
  nh.getParam("thrust_min", thrust_min_);
  nh.getParam("omega_max", omega_max_);
  nh.getParam("omega_yaw_max", omega_yaw_max_);
  nh.getParam("v_plus", v_plus_);
  nh.getParam("robot_l", robot_l_);
  nh.getParam("robot_r", robot_r_);
  nh.getParam("platform_r", platform_r_);
  nh.getParam("rhoT", rhoT_);
  nh.getParam("rhoVt", rhoVt_);
  nh.getParam("rhoP", rhoP_);
  nh.getParam("rhoV", rhoV_);
  nh.getParam("rhoA", rhoA_);
  nh.getParam("rhoThrust", rhoThrust_);
  nh.getParam("rhoOmega", rhoOmega_);
  nh.getParam("rhoPerchingCollision", rhoPerchingCollision_);
  nh.getParam("pause_debug", pause_debug_);

  // cone safety envelope params
  nh.param("rhoCone", rhoCone_, 0.0);
  nh.param("cone_theta", cone_theta_, 0.5235987756);
  nh.param("cone_r0", cone_r0_, 0.5);
  nh.param("logistic_k", logistic_k_, 2.0);
  nh.param("logistic_d_th", logistic_d_th_, 3.0);

  // perception params (optional)
  nh.param("use_perception", use_perception_, false);
  nh.param("rhoPerception", rhoPerception_, 0.0);
  nh.param("perception_dmin", perception_dmin_, 0.0);
  nh.param("perception_dmax", perception_dmax_, 0.0);
  nh.param("cam_fx", cam_fx_, 390.2439024390244);
  nh.param("cam_fy", cam_fy_, 375.0);
  nh.param("cam_cx", cam_cx_, 320.0);
  nh.param("cam_cy", cam_cy_, 240.0);

  double rpy_roll = 0.0, rpy_pitch = 1.57079632679, rpy_yaw = 0.0;
  nh.param("R_bc_roll", rpy_roll, rpy_roll);
  nh.param("R_bc_pitch", rpy_pitch, rpy_pitch);
  nh.param("R_bc_yaw", rpy_yaw, rpy_yaw);
  Eigen::AngleAxisd Rx(rpy_roll, Eigen::Vector3d::UnitX());
  Eigen::AngleAxisd Ry(rpy_pitch, Eigen::Vector3d::UnitY());
  Eigen::AngleAxisd Rz(rpy_yaw, Eigen::Vector3d::UnitZ());
  q_bc_ = (Rz * Ry * Rx);

  nh.param("t_bc_x", t_bc_.x(), 0.0);
  nh.param("t_bc_y", t_bc_.y(), 0.0);
  nh.param("t_bc_z", t_bc_.z(), 0.0);

  // perception visualization (optional)
  nh.param("vis_perception", vis_perception_, false);
  nh.param("vis_perception_every_n", vis_perception_every_n_, 10);
  nh.param<std::string>("vis_perception_prefix", vis_perception_prefix_, std::string("perception"));
  last_vis_perception_stamp_ = ros::Time(0);

  visPtr_ = std::make_shared<vis_utils::VisUtils>(nh);
}

bool TrajOpt::projectTargetToUvNorm(const Eigen::Vector3d& pos,
                                   const Eigen::Vector3d& acc,
                                   const Eigen::Vector3d& car_p,
                                   Eigen::Vector2d& uv_norm,
                                   Eigen::Vector2d& uv_px,
                                   double& x_cam) const {
  Eigen::Vector3d thrust_f = acc - g_;
  if (thrust_f.squaredNorm() < 1e-8) {
    return false;
  }
  const Eigen::Vector3d zb = thrust_f.normalized();

  Eigen::Vector3d xb = Eigen::Vector3d::UnitX();
  Eigen::Vector3d yb = zb.cross(xb);
  if (yb.squaredNorm() < 1e-8) {
    xb = Eigen::Vector3d::UnitY();
    yb = zb.cross(xb);
  }
  yb.normalize();
  xb = yb.cross(zb);
  xb.normalize();
  Eigen::Matrix3d R_wb;
  R_wb.col(0) = xb;
  R_wb.col(1) = yb;
  R_wb.col(2) = zb;

  const Eigen::Vector3d Q_b = R_wb.transpose() * (car_p - pos);
  const Eigen::Vector3d Q_c = q_bc_.inverse() * (Q_b - t_bc_);

  x_cam = Q_c.x();
  double x = x_cam;
  if (x <= 1e-6) {
    x = 1e-6;
  }
  const double y = Q_c.y();
  const double z = Q_c.z();

  uv_norm.x() = y / x;
  uv_norm.y() = z / x;
  uv_px.x() = cam_fx_ * uv_norm.x() + cam_cx_;
  uv_px.y() = cam_fy_ * uv_norm.y() + cam_cy_;
  return true;
}

void TrajOpt::publishPerceptionViz(const Eigen::Vector3d& pos,
                                  const Eigen::Vector3d& acc,
                                  const Eigen::Vector3d& car_p,
                                  const bool in_fov_guess) {
  if (!vis_perception_ || !visPtr_) {
    return;
  }

  const ros::Time now = ros::Time::now();
  // time throttle to avoid RViz overload
  if ((now - last_vis_perception_stamp_).toSec() < 0.02) {
    return;
  }
  last_vis_perception_stamp_ = now;

  Eigen::Vector2d uv_norm, uv_px;
  double x_cam = 0.0;
  if (!projectTargetToUvNorm(pos, acc, car_p, uv_norm, uv_px, x_cam)) {
    return;
  }

  geometry_msgs::PointStamped uv_norm_msg;
  uv_norm_msg.header.stamp = now;
  uv_norm_msg.header.frame_id = "camera";
  uv_norm_msg.point.x = uv_norm.x();
  uv_norm_msg.point.y = uv_norm.y();
  uv_norm_msg.point.z = x_cam;
  visPtr_->pub_msg(uv_norm_msg, vis_perception_prefix_ + "/uv_norm");

  geometry_msgs::PointStamped uv_px_msg;
  uv_px_msg.header.stamp = now;
  uv_px_msg.header.frame_id = "camera";
  uv_px_msg.point.x = uv_px.x();
  uv_px_msg.point.y = uv_px.y();
  uv_px_msg.point.z = x_cam;
  visPtr_->pub_msg(uv_px_msg, vis_perception_prefix_ + "/uv_px");

  std_msgs::Bool in_fov_msg;
  in_fov_msg.data = in_fov_guess;
  visPtr_->pub_msg(in_fov_msg, vis_perception_prefix_ + "/in_fov");

  std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> segs;
  segs.emplace_back(pos, car_p);
  visPtr_->visualize_pairline(segs, vis_perception_prefix_ + "/ray");

  visPtr_->visualize_a_ball(pos, 0.05, vis_perception_prefix_ + "/drone", vis_utils::blue, 0.8);
  visPtr_->visualize_a_ball(car_p, 0.06, vis_perception_prefix_ + "/target", in_fov_guess ? vis_utils::green : vis_utils::red, 0.9);

  visualization_msgs::Marker txt;
  txt.header.frame_id = "world";
  txt.header.stamp = now;
  txt.ns = vis_perception_prefix_ + "/text";
  txt.id = 0;
  txt.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
  txt.action = visualization_msgs::Marker::ADD;
  txt.pose.position.x = pos.x();
  txt.pose.position.y = pos.y();
  txt.pose.position.z = pos.z() + 0.3;
  txt.pose.orientation.w = 1.0;
  txt.scale.z = 0.18;
  txt.color.a = 1.0;
  txt.color.r = 1.0;
  txt.color.g = 1.0;
  txt.color.b = 1.0;
  std::ostringstream ss;
  ss.setf(std::ios::fixed);
  ss.precision(2);
  ss << "uv_norm=[" << uv_norm.x() << "," << uv_norm.y() << "]";
  ss << (x_cam <= 0.0 ? " (behind)" : "");
  txt.text = ss.str();
  visPtr_->pub_msg(txt, vis_perception_prefix_ + "/text_marker");
}

// Paper (30)-(33): image-space perception cost with distance gating.
// - world frame w, body frame b, camera frame c
// - p: drone position in world (here pos), q: drone attitude (here inferred from acc -> zb)
// - o: target position in world (here car_p)
// We implement a soft penalty to keep the target close to image center.
bool TrajOpt::grad_cost_perception(const Eigen::Vector3d& pos,
                                  const Eigen::Vector3d& acc,
                                  const Eigen::Vector3d& car_p,
                                  Eigen::Vector3d& gradp,
                                  Eigen::Vector3d& grada,
                                  Eigen::Vector3d& grad_car_p,
                                  double& cost) {
  gradp.setZero();
  grada.setZero();
  grad_car_p.setZero();
  cost = 0.0;

  // Snapshot runtime-tuned parameters (may be updated by dynamic_reconfigure).
  double rhoPerception = 0.0;
  double perception_dmin = 0.0;
  double perception_dmax = 0.0;
  {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    rhoPerception = rhoPerception_;
    perception_dmin = perception_dmin_;
    perception_dmax = perception_dmax_;
  }

  if (rhoPerception <= 0.0) {
    return false;
  }

  // Distance gating variable (paper uses squared distances)
  const Eigen::Vector3d dp = (pos - car_p);
  const double d2 = dp.squaredNorm();
  const double dmin2 = perception_dmin * perception_dmin;

  // Use smoothed01 as a C1 gate in [dmin, dmax].
  // IMPORTANT: if dmax<=0, we treat it as "no upper bound" to avoid Inf in Fdmax.
  double gmin = 0.0, gmax = 0.0;
  const double Fdmin = d2 - dmin2;
  const double Le_min = smoothed01(Fdmin, gmin);  // ~0 when d<dmin, ~1 after

  double Le_max = 1.0;
  if (perception_dmax > 0.0) {
    const double dmax2 = perception_dmax * perception_dmax;
    // ROS_INFO("d2=%.3f, dmax2=%.3f", d2, dmax2);
    if (d2 > dmax2 + 10.0) {
      // Fast reject when very far away (avoid tiny gradients wasting compute)
      return false;
    }
    const double Fdmax = dmax2 - d2;
    Le_max = smoothed01(Fdmax, gmax);  // ~0 when d>dmax, ~1 before
  } else {
    gmax = 0.0;
    Le_max = 1.0;
  }

  const double gate = Le_min * Le_max;
  if (gate == 0.0) {
    return false;
  }

  if (!std::isfinite(d2) || !std::isfinite(gate) || !finite3(pos) || !finite3(car_p) || !finite3(acc)) {
    Eigen::Vector3d Qc_nan(0, 0, 0);
    const double thrust_n = (acc - g_).norm();
    dbgPrintOncePerSecPerception("nonfinite-input-or-gate", pos, acc, car_p, d2, gate, 0.0, Qc_nan, 0.0, 0.0, thrust_n);
    return false;
  }

  // Approximate body attitude from acceleration (same as other constraints)
  // zb (body z in world) aligns with thrust
  Eigen::Vector3d thrust_f = acc - g_;
  if (thrust_f.squaredNorm() < 1e-8) {
    return false;
  }
  if (!std::isfinite(thrust_f.squaredNorm())) {
    Eigen::Vector3d Qc_nan(0, 0, 0);
    dbgPrintOncePerSecPerception("nonfinite-thrust", pos, acc, car_p, d2, gate, 0.0, Qc_nan, 0.0, 0.0, thrust_f.norm());
    return false;
  }
  const Eigen::Vector3d zb = thrust_f.normalized();

  // Construct a body frame rotation R_wb from zb with a fixed yaw=0 (matching existing convention)
  // NOTE: This matches the repo's simplified attitude model and lets us compute an attitude gradient
  //       w.r.t. the thrust direction (and then backprop to acceleration via f_DN).
  Eigen::Vector3d xb = Eigen::Vector3d::UnitX();
  Eigen::Vector3d yb = zb.cross(xb);
  if (yb.squaredNorm() < 1e-8) {
    xb = Eigen::Vector3d::UnitY();
    yb = zb.cross(xb);
  }
  yb.normalize();
  xb = yb.cross(zb);
  xb.normalize();
  Eigen::Matrix3d R_wb;
  R_wb.col(0) = xb;
  R_wb.col(1) = yb;
  R_wb.col(2) = zb;

  // (30a) ^b Q = R(^b q_w) ( ^w o - p )
  const Eigen::Vector3d p_w = pos;
  const Eigen::Vector3d o_w = car_p;
  const Eigen::Vector3d Q_b = R_wb.transpose() * (o_w - p_w);

  // (30b) ^c Q = R(^c q_b) ( ^b Q - ^b t_c )
  const Eigen::Vector3d Q_c = q_bc_.inverse() * (Q_b - t_bc_);
  double x = Q_c.x();
  const double y = Q_c.y();
  const double z = Q_c.z();
  
  // FIX: Linearized penalty model for x < 0.2m (avoid 1/x^2 explosion/singularity)
  double lin_thr = 0.2;
  double inv_x2, d_inv_x2_dx;
  double x_for_debug = x;

  if (x >= lin_thr) {
    double x2 = x * x;
    inv_x2 = 1.0 / x2;
    d_inv_x2_dx = -2.0 / (x2 * x);
  } else {
    // F(x) = 1/x^2 -> F'(x) = -2/x^3
    double d = lin_thr;
    double d2 = d * d;
    double d3 = d2 * d;
    double val_d = 1.0 / d2;
    double der_d = -2.0 / d3;
    // Linear continuation: val = val_d + der_d * (x - d)
    inv_x2 = val_d + der_d * (x - d);
    d_inv_x2_dx = der_d;
    x_for_debug = std::max(x, 1e-3);
  }

  const double fx_y = cam_fx_ * y;
  const double fy_z = cam_fy_ * z;
  const double num_sq = fx_y * fx_y + fy_z * fy_z;
  
  // Fp = (u^2 + v^2) = ( (fx*y)^2 + (fy*z)^2 ) * inv_x2
  const double Fp = num_sq * inv_x2;

  // For debug checks only
  const double u_c = fx_y / x_for_debug;
  const double v_c = fy_z / x_for_debug;

  if (!finite3(Q_c) || !std::isfinite(inv_x2) || !std::isfinite(Fp)) {
    dbgPrintOncePerSecPerception("nonfinite-projection", pos, acc, car_p, d2, gate, Fp, Q_c, u_c, v_c, thrust_f.norm());
    return false;
  }

  // Jp = gate * Fp 
  cost = rhoPerception * gate * Fp;
  if (!std::isfinite(cost)) {
    dbgPrintOncePerSecPerception("nonfinite-cost", pos, acc, car_p, d2, gate, Fp, Q_c, u_c, v_c, thrust_f.norm());
    return false;
  }

  // Gradients
  // Fp = N * I(x) where N = num_sq, I(x) = inv_x2
  Eigen::Vector3d dFp_dQc;
  dFp_dQc.x() = num_sq * d_inv_x2_dx;
  dFp_dQc.y() = 2.0 * cam_fx_ * cam_fx_ * y * inv_x2;
  dFp_dQc.z() = 2.0 * cam_fy_ * cam_fy_ * z * inv_x2;

  // dg/d(d2): gate = Le_min * Le_max
  // dLe_min/d(d2) = gmin * dFdmin/d(d2) = gmin * 1
  // dLe_max/d(d2) = gmax * dFdmax/d(d2) = gmax * (-1)
  const double dgate_dd2 = (gmin * Le_max) + (Le_min * gmax * (-1.0));

  // d(d2)/d(pos) = 2*(pos - car_p), d(d2)/d(car_p) = -2*(pos - car_p)
  const Eigen::Vector3d dd2_dpos = 2.0 * (pos - car_p);
  const Eigen::Vector3d dd2_dcar = -dd2_dpos;

  // Chain: J = rho * ( gate * Fp )
  // dJ = rho * ( gate*dFp + Fp*dgate )
  // For now we propagate only through point position and target position (ignore attitude derivative part here).
  // dFp w.r.t world: Qc <- Qb <- (o_w - p_w)
  // dQc/dQb = R_cb = q_bc^{-1}
  const Eigen::Matrix3d R_cb = q_bc_.inverse().toRotationMatrix();

  // dFp/dQb = (dQc/dQb)^T * dFp/dQc
  const Eigen::Vector3d dFp_dQb = R_cb.transpose() * dFp_dQc;
  // dFp/dp_w = -R_bw^T * dFp_dQb, dFp/do_w = R_bw^T * dFp_dQb
  const Eigen::Vector3d dFp_dpw = -R_wb * dFp_dQb;
  const Eigen::Vector3d dFp_dow = R_wb * dFp_dQb;

  const double rho = rhoPerception;
  gradp = rho * (gate * dFp_dpw + Fp * dgate_dd2 * dd2_dpos);
  grad_car_p = rho * (gate * dFp_dow + Fp * dgate_dd2 * dd2_dcar);

  // Attitude gradient (paper (35) in spirit): propagate through R_wb (built from zb)
  // We compute dFp/dzb, then backprop to acceleration via zb = normalize(thrust_f).
  // 1) dFp/dQb = dFp_dQb (computed above)
  // 2) Qb = R_wb^T * (o_w - p_w)
  //    => dQb/dzb is non-trivial because R_wb depends on zb
  
  const Eigen::Vector3d s_w = (o_w - p_w);
  
  // Partial derivatives of Fp w.r.t components of Qb
  const double C1 = dFp_dQb.x();
  const double C2 = dFp_dQb.y();
  const double C3 = dFp_dQb.z();

  // 1. Term from Q_b.z = zb.s => grad = C3 * s
  Eigen::Vector3d dFp_dzb = C3 * s_w;

  // 2. Term from Q_b.y and Q_b.x (dependent on yb and xb which depend on zb)
  // Logic matches forward pass construction of yb and xb.
  Eigen::Vector3d ex = Eigen::Vector3d::UnitX();
  Eigen::Vector3d v0 = zb.cross(ex);
  double n0 = v0.norm();

  // If zb aligns with X, forward pass switches to UnitY (lines 965-970)
  if (n0 < 1e-4) {
      ex = Eigen::Vector3d::UnitY();
      v0 = zb.cross(ex);
      n0 = v0.norm();
  }

  // If still singular, we can't do much (shouldn't happen for UnitX then UnitY unless zb is 0)
  if (n0 > 1e-4) {
    Eigen::Vector3d yb_curr = v0 / n0; // Recompute yb locally to be sure
    Eigen::Matrix3d Py = Eigen::Matrix3d::Identity() - yb_curr * yb_curr.transpose();
    
    // Sex * u = ex x u. 
    // dl/d(yb) = C2. s.d(yb) = (Sex * Py * s)^T dzb / n0
    // => grad = Sex * Py * s / n0
    Eigen::Vector3d Sex_Py_s = ex.cross(Py * s_w);
    Eigen::Vector3d grad_from_y = (C2 / n0) * Sex_Py_s;

    // 3. Term from Q_b.x = xb.s
    // xb = yb x zb
    // s.d(xb) = s.(yb x dzb - zb x dyb) = (s x yb).dzb - (s x zb).dyb
    // Part A: (s x yb) . dzb
    Eigen::Vector3d grad_x_A = s_w.cross(yb_curr);
    
    // Part B: -(s x zb).dyb = -w.dyb
    // -w.dyb = -w^T * Py * (-Sex) * dzb / n0 = (Sex * Py * w)^T dzb / n0
    // But we verified derivation: grad = -1/n0 * Sex * Py * w
    Eigen::Vector3d w = s_w.cross(zb);
    Eigen::Vector3d Sex_Py_w = ex.cross(Py * w);
    Eigen::Vector3d grad_x_B = -(1.0 / n0) * Sex_Py_w;

    Eigen::Vector3d grad_from_x = C1 * (grad_x_A + grad_x_B);

    if (grad_from_y.allFinite() && grad_from_x.allFinite()) {
      dFp_dzb += grad_from_y + grad_from_x;
    }
  }

  // Also gate depends on distance only, so no attitude term from gate in this simplified model.
  Eigen::Vector3d dJ_dzb = rho * gate * dFp_dzb;

  if (!dJ_dzb.allFinite()) {
    dJ_dzb.setZero();
  }

  // Backprop: zb = normalize(thrust_f), thrust_f = acc - g
  // dJ/dacc = (d zb / d thrust_f)^T * dJ/dzb
  grada = f_DN(thrust_f).transpose() * dJ_dzb;

  if (!gradp.allFinite() || !grada.allFinite() || !grad_car_p.allFinite()) {
    // Prevent LBFGSERR_INVALID_FUNCVAL
    dbgPrintOncePerSecPerception("nonfinite-grad", pos, acc, car_p, d2, gate, Fp, Q_c, u_c, v_c, thrust_f.norm());
    gradp.setZero();
    grada.setZero();
    grad_car_p.setZero();
    cost = 0.0;
    return false;
  }

  return true;
}

bool TrajOpt::grad_cost_v(const Eigen::Vector3d& v,
                          Eigen::Vector3d& gradv,
                          double& costv) {
  double vpen = v.squaredNorm() - vmax_ * vmax_;
  if (vpen > 0) {
    double grad = 0;
    costv = smoothedL1(vpen, grad);
    gradv = rhoV_ * grad * 2 * v;
    costv *= rhoV_;
    return true;
  }
  return false;
}

bool TrajOpt::grad_cost_thrust(const Eigen::Vector3d& a,
                               Eigen::Vector3d& grada,
                               double& costa) {
  bool ret = false;
  grada.setZero();
  costa = 0;
  Eigen::Vector3d thrust_f = a - g_;
  double max_pen = thrust_f.squaredNorm() - thrust_max_ * thrust_max_;
  if (max_pen > 0) {
    double grad = 0;
    costa = rhoThrust_ * smoothedL1(max_pen, grad);
    grada = rhoThrust_ * 2 * grad * thrust_f;
    ret = true;
  }

  double min_pen = thrust_min_ * thrust_min_ - thrust_f.squaredNorm();
  if (min_pen > 0) {
    double grad = 0;
    costa = rhoThrust_ * smoothedL1(min_pen, grad);
    grada = -rhoThrust_ * 2 * grad * thrust_f;
    ret = true;
  }

  return ret;
}

// using hopf fibration:
// [a,b,c] = thrust.normalized()
// \omega_1 = sin(\phi) \dot{a] - cos(\phi) \dot{b} - (a sin(\phi) - b cos(\phi)) (\dot{c}/(1+c))
// \omega_2 = cos(\phi) \dot{a] - sin(\phi) \dot{b} - (a cos(\phi) - b sin(\phi)) (\dot{c}/(1+c))
// \omega_3 = (b \dot{a} - a \dot(b)) / (1+c)
// || \omega_12 ||^2 = \omega_1^2 + \omega_2^2 = \dot{a}^2 + \dot{b}^2 + \dot{c}^2

bool TrajOpt::grad_cost_omega(const Eigen::Vector3d& a,
                              const Eigen::Vector3d& j,
                              Eigen::Vector3d& grada,
                              Eigen::Vector3d& gradj,
                              double& cost) {
  Eigen::Vector3d thrust_f = a - g_;
  Eigen::Vector3d zb_dot = f_DN(thrust_f) * j;
  double omega_12_sq = zb_dot.squaredNorm();
  double pen = omega_12_sq - omega_max_ * omega_max_;
  if (pen > 0) {
    double grad = 0;
    cost = smoothedL1(pen, grad);

    Eigen::Vector3d grad_zb_dot = 2 * zb_dot;
    // std::cout << "grad_zb_dot: " << grad_zb_dot.transpose() << std::endl;
    gradj = f_DN(thrust_f).transpose() * grad_zb_dot;
    grada = f_D2N(thrust_f, j).transpose() * grad_zb_dot;

    cost *= rhoOmega_;
    grad *= rhoOmega_;
    grada *= grad;
    gradj *= grad;

    return true;
  }
  return false;
}
bool TrajOpt::grad_cost_omega_yaw(const Eigen::Vector3d& a,
                                  const Eigen::Vector3d& j,
                                  Eigen::Vector3d& grada,
                                  Eigen::Vector3d& gradj,
                                  double& cost) {
  // TODO
  return false;
}

bool TrajOpt::grad_cost_floor(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& p,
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
}// plate: \Epsilon = \left{ x = RBu + c | \norm(u) \leq r \right}
// x \in R_{3\times1}, u \in R_{2\times1}, B \in R_{3\times2}
// c: center of the plate; p: center of the drone bottom
//  c = p - l * z_b
// plane: a^T x \leq b
//        a^T(RBu + c) \leq b
//        a^T(RBu + p - l * z_b) \leq b
//        u^T(B^T R^T a) + a^Tp - a^T*l*z_b - b \leq 0
//        r \norm(B^T R^T a) + a^Tp - a^T*l*z_b - b \leq 0
// B^T R^T = [1-2y^2,    2xy, -2yw;
//               2xy, 1-2x^2,  2xw]
// B^T R^T = [1-a^2/(1+c),   -ab/(1+c), -a;
//              -ab/(1+c), 1-b^2/(1+c), -b]
bool TrajOpt::grad_cost_perching_collision(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& pos,
                                           const Eigen::Vector3d& acc,
                                           const Eigen::Vector3d& car_p,
                                           Eigen::Vector3d& gradp,
                                           Eigen::Vector3d& grada,
                                           Eigen::Vector3d& grad_car_p,
                                           double& cost) {
  static double eps = 1e-6;

  double dist_sqr = (pos - car_p).squaredNorm();
  double safe_r = platform_r_ + robot_r_;
  double safe_r_sqr = safe_r * safe_r;
  double pen_dist = safe_r_sqr - dist_sqr;
  pen_dist /= safe_r_sqr;
  double grad_dist = 0;
  double var01 = smoothed01(pen_dist, grad_dist);
  if (var01 == 0) {
    return false;
  }
  Eigen::Vector3d gradp_dist = grad_dist * 2 * (car_p - pos);
  Eigen::Vector3d grad_carp_dist = -gradp_dist;

  Eigen::Vector3d a_i = -tail_q_v;
  double b_i = a_i.dot(car_p);

  Eigen::Vector3d thrust_f = acc - g_;
  Eigen::Vector3d zb = f_N(thrust_f);

  Eigen::MatrixXd BTRT(2, 3);
  double a = zb.x();
  double b = zb.y();
  double c = zb.z();

  double c_1 = 1.0 / (1 + c);

  BTRT(0, 0) = 1 - a * a * c_1;
  BTRT(0, 1) = -a * b * c_1;
  BTRT(0, 2) = -a;
  BTRT(1, 0) = -a * b * c_1;
  BTRT(1, 1) = 1 - b * b * c_1;
  BTRT(1, 2) = -b;

  Eigen::Vector2d v2 = BTRT * a_i;
  double v2_norm = sqrt(v2.squaredNorm() + eps);
  double pen = a_i.dot(pos) - (robot_l_ - 0.005) * a_i.dot(zb) - b_i + robot_r_ * v2_norm;

  if (pen > 0) {
    double grad = 0;
    cost = smoothedL1(pen, grad);
    // gradients: pos, car_p, v2
    gradp = a_i;
    grad_car_p = -a_i;
    Eigen::Vector2d grad_v2 = robot_r_ * v2 / v2_norm;

    Eigen::MatrixXd pM_pa(2, 3), pM_pb(2, 3), pM_pc(2, 3);
    double c2_1 = c_1 * c_1;

    pM_pa(0, 0) = -2 * a * c_1;
    pM_pa(0, 1) = -b * c_1;
    pM_pa(0, 2) = -1;
    pM_pa(1, 0) = -b * c_1;
    pM_pa(1, 1) = 0;
    pM_pa(1, 2) = 0;

    pM_pb(0, 0) = 0;
    pM_pb(0, 1) = -a * c_1;
    pM_pb(0, 2) = 0;
    pM_pb(1, 0) = -a * c_1;
    pM_pb(1, 1) = -2 * b * c_1;
    pM_pb(1, 2) = -1;

    pM_pc(0, 0) = a * a * c2_1;
    pM_pc(0, 1) = a * b * c2_1;
    pM_pc(0, 2) = 0;
    pM_pc(1, 0) = a * b * c2_1;
    pM_pc(1, 1) = b * b * c2_1;
    pM_pc(1, 2) = 0;

    Eigen::MatrixXd pv2_pzb(2, 3);
    pv2_pzb.col(0) = pM_pa * a_i;
    pv2_pzb.col(1) = pM_pb * a_i;
    pv2_pzb.col(2) = pM_pc * a_i;

    Eigen::Vector3d grad_zb = pv2_pzb.transpose() * grad_v2 - robot_l_ * a_i;

    grada = f_DN(thrust_f).transpose() * grad_zb;

    grad *= var01;
    gradp_dist *= cost;
    grad_carp_dist *= cost;
    cost *= var01;
    gradp = grad * gradp + gradp_dist;
    grada *= grad;
    grad_car_p = grad * grad_car_p + grad_carp_dist;

    cost *= rhoPerchingCollision_;
    gradp *= rhoPerchingCollision_;
    grada *= rhoPerchingCollision_;
    grad_car_p *= rhoPerchingCollision_;

    // std::cout << "var01: " << var01 << std::endl;

    return true;
  }
  return false;
}

bool TrajOpt::check_collilsion(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& pos,
                               const Eigen::Vector3d& acc,
                               const Eigen::Vector3d& car_p) {
  if ((pos - car_p).norm() > platform_r_) {
    return false;
  }
  static double eps = 1e-6;

  Eigen::Vector3d a_i = -tail_q_v;
  double b_i = a_i.dot(car_p);

  Eigen::Vector3d thrust_f = acc - g_;
  Eigen::Vector3d zb = f_N(thrust_f);

  Eigen::MatrixXd BTRT(2, 3);
  double a = zb.x();
  double b = zb.y();
  double c = zb.z();

  double c_1 = 1.0 / (1 + c);

  BTRT(0, 0) = 1 - a * a * c_1;
  BTRT(0, 1) = -a * b * c_1;
  BTRT(0, 2) = -a;
  BTRT(1, 0) = -a * b * c_1;
  BTRT(1, 1) = 1 - b * b * c_1;
  BTRT(1, 2) = -b;

  Eigen::Vector2d v2 = BTRT * a_i;
  double v2_norm = sqrt(v2.squaredNorm() + eps);
  double pen = a_i.dot(pos) - (robot_l_ - 0.005) * a_i.dot(zb) - b_i + robot_r_ * v2_norm;

  return pen > 0;
}

bool TrajOpt::feasibleCheck(Trajectory& traj) {
  double dt = 0.01;
  for (double t = 0; t < traj.getTotalDuration(); t += dt) {
    Eigen::Vector3d p = traj.getPos(t);
    Eigen::Vector3d a = traj.getAcc(t);
    Eigen::Vector3d j = traj.getJer(t);
    Eigen::Vector3d thrust = a - g_;
    Eigen::Vector3d zb_dot = f_DN(thrust) * j;
    double omega12 = zb_dot.norm();
    if (omega12 > omega_max_ + 0.2) {
      return false;
    }
    if (p.z() < 0.1) {
      return false;
    }
  }
  return true;
}

bool TrajOpt::grad_cost_glide_cone(const Eigen::Vector3d& tail_q_v, 
                                   const Eigen::Vector3d& pos,
                                   const Eigen::Vector3d& car_p,
                                   Eigen::Vector3d& gradp,
                                   Eigen::Vector3d& grad_car_p,
                                   double& cost) {
  if (rhoCone_ <= 0.0) return false;

  Eigen::Vector3d d_p = pos - car_p;
  double d = d_p.norm();
  if (d < 1e-4) return false;

  // axis h
  double h = d_p.dot(tail_q_v);
  
  // radial off
  Eigen::Vector3d d_p_perp = d_p - h * tail_q_v;
  double r_perp = d_p_perp.norm();
  
  // limit
  double R_allow = h * std::tan(cone_theta_) + cone_r0_;

  double g = r_perp - R_allow;
  if (g <= 0.0) return false;

  // Logistic
  double exp_val = std::exp(logistic_k_ * (d - logistic_d_th_));
  double sigma = 1.0 / (1.0 + exp_val);

  double g2 = g * g;
  double g3 = g2 * g;

  cost = rhoCone_ * sigma * g3;

  double d_sigma_d_d = -logistic_k_ * sigma * (1.0 - sigma);
  Eigen::Vector3d grad_d_pos = d_p / d;
  Eigen::Vector3d grad_sigma_pos = d_sigma_d_d * grad_d_pos;

  Eigen::Vector3d grad_h_pos = tail_q_v;
  Eigen::Vector3d grad_R_allow_pos = std::tan(cone_theta_) * grad_h_pos;
  Eigen::Vector3d grad_r_perp_pos;
  if (r_perp > 1e-4) {
      grad_r_perp_pos = d_p_perp / r_perp;
  } else {
      grad_r_perp_pos.setZero();
  }

  Eigen::Vector3d grad_g_pos = grad_r_perp_pos - grad_R_allow_pos;

  gradp = rhoCone_ * (grad_sigma_pos * g3 + sigma * 3.0 * g2 * grad_g_pos);
  grad_car_p = -gradp;

  return true;
}

}  // namespace traj_opt
