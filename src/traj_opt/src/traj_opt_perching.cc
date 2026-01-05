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

static Eigen::Vector3d car_p_, car_v_;
static Eigen::Vector3d tail_q_v_;
static Eigen::Vector3d g_(0, 0, -9.8);
static Eigen::Vector3d land_v_;
static Eigen::Vector3d v_t_x_, v_t_y_;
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
  obj.grad_cost_visibility(pos, acc, car_p, gp, ga, gc, c0);

  const double eps = 1e-4;
  Eigen::Vector3d fd_gp;
  for (int k = 0; k < 3; ++k) {
    Eigen::Vector3d p1 = pos;
    Eigen::Vector3d p2 = pos;
    p1(k) += eps;
    p2(k) -= eps;
    Eigen::Vector3d tmp1, tmp2, tmp3;
    double c1 = 0.0, c2 = 0.0;
    obj.grad_cost_visibility(p1, acc, car_p, tmp1, tmp2, tmp3, c1);
    obj.grad_cost_visibility(p2, acc, car_p, tmp1, tmp2, tmp3, c2);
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
static void forwardTailV(const Eigen::Ref<const Eigen::Vector2d>& xy,
                         Eigen::Ref<Eigen::Vector3d> tailV) {
  tailV = land_v_ + xy.x() * v_t_x_ + xy.y() * v_t_y_;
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
  Eigen::Vector3d tailV, grad_tailV;
  // Gao et al. 2024: p_dot(T) = v_s + nu (assuming z_s_dot = 0)
  // nu is tangential velocity (vt)
  tailV = car_v_ + vt.x() * v_t_x_ + vt.y() * v_t_y_;

  Eigen::MatrixXd tailS(3, 4);
  // Gao et al. 2024: p(T) = p_s - l_bar * z_s
  tailS.col(0) = car_p_ + car_v_ * obj.N_ * dT - tail_q_v_ * obj.l_bar_;
  tailS.col(1) = tailV;
  // Gao et al. 2024: p_ddot(T) = tau_e * z_s - g * e3
  tailS.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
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

  obj.mincoOpt_.gdT += obj.mincoOpt_.gdTail.col(0).dot(obj.N_ * car_v_);
  grad_tailV = obj.mincoOpt_.gdTail.col(1);
  double grad_thrust = obj.mincoOpt_.gdTail.col(2).dot(tail_q_v_);
  addLayerThrust(tail_f, grad_thrust, grad_f);

  // J_nu = rhoNu * ||nu||^2
  if (obj.rhoNu_ > 0) {
    grad_vt.x() = grad_tailV.dot(v_t_x_);
    grad_vt.y() = grad_tailV.dot(v_t_y_);
    double vt_sqr = vt.squaredNorm();
    cost += obj.rhoNu_ * vt_sqr;
    grad_vt += obj.rhoNu_ * 2 * vt;
  } else {
    // Fallback to old rhoVt if rhoNu is not set (or for backward compatibility)
    if (obj.rhoVt_ > -1) {
        grad_vt.x() = grad_tailV.dot(v_t_x_);
        grad_vt.y() = grad_tailV.dot(v_t_y_);
        double vt_sqr = vt.squaredNorm();
        cost += obj.rhoVt_ * vt_sqr;
        grad_vt += obj.rhoVt_ * 2 * vt;
    }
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
    Eigen::Vector3d tailV;
    forwardTailV(vt, tailV);

    Eigen::MatrixXd tailS(3, 4);
    tailS.col(0) = car_p_ + car_v_ * T + tail_q_v_ * obj.robot_l_;
    tailS.col(1) = tailV;
    tailS.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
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
                            const Eigen::Vector3d& car_p,
                            const Eigen::Vector3d& car_v,
                            const Eigen::Quaterniond& land_q,
                            const int& N,
                            Trajectory& traj,
                            const double& t_replan) {
  N_ = N;
  dim_t_ = 1;
  dim_p_ = N_ - 1;
  x_ = new double[dim_t_ + 3 * dim_p_ + 1 + 2];  // 1: tail thrust; 2: tail vt
  double& t = x_[0];
  Eigen::Map<Eigen::MatrixXd> P(x_ + dim_t_, 3, dim_p_);
  double& tail_f = x_[dim_t_ + 3 * dim_p_];
  Eigen::Map<Eigen::Vector2d> vt(x_ + dim_t_ + 3 * dim_p_ + 1);
  car_p_ = car_p;
  car_v_ = car_v;
  // std::cout << "land_q: "
  //           << land_q.w() << ","
  //           << land_q.x() << ","
  //           << land_q.y() << ","
  //           << land_q.z() << "," << std::endl;
  q2v(land_q, tail_q_v_);
  thrust_middle_ = (thrust_max_ + thrust_min_) / 2;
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
    // Gao et al. 2024: p(T) = p_s - l_bar * z_s
    bvp_f.col(0) = car_p_ - tail_q_v_ * l_bar_;
    // Gao et al. 2024: p_dot(T) = v_s + nu (initially nu=0)
    bvp_f.col(1) = car_v_;
    bvp_f.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
    bvp_f.col(3).setZero();
    double T_bvp = (bvp_f.col(0) - bvp_i.col(0)).norm() / vmax_;
    CoefficientMat coeffMat;
    double max_omega = 0;
    do {
      T_bvp += 1.0;
      bvp_f.col(0) = car_p_ + car_v_ * T_bvp - tail_q_v_ * l_bar_;
      bvp(T_bvp, bvp_i, bvp_f, coeffMat);
      std::vector<double> durs{T_bvp};
      std::vector<CoefficientMat> coeffs{coeffMat};
      Trajectory traj(durs, coeffs);
      max_omega = getMaxOmega(traj);
    } while (max_omega > 1.5 * omega_max_);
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
  Eigen::Vector3d tailV;
  // forwardTailV(vt, tailV);
  tailV = car_v_ + vt.x() * v_t_x_ + vt.y() * v_t_y_;

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_p_ + car_v_ * T - tail_q_v_ * l_bar_;
  tailS.col(1) = tailV;
  tailS.col(2) = forward_thrust(tail_f) * tail_q_v_ + g_;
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

      if (grad_cost_floor(pos, grad_tmp, cost_tmp)) {
        grad_p += grad_tmp;
        cost_inner += cost_tmp;
        dbgCostCheck("floor.cost_tmp", cost_tmp);
      }

      if (grad_cost_v(vel, grad_tmp, cost_tmp)) {
        grad_v += grad_tmp;
        cost_inner += cost_tmp;
        dbgCostCheck("vel.cost_tmp", cost_tmp);
      }

      if (grad_cost_thrust(acc, grad_tmp, cost_tmp)) {
        grad_a += grad_tmp;
        cost_inner += cost_tmp;
        dbgCostCheck("thrust.cost_tmp", cost_tmp);
      }

      if (grad_cost_omega(acc, jer, grad_tmp, grad_tmp2, cost_tmp)) {
        grad_a += grad_tmp;
        grad_j += grad_tmp2;
        cost_inner += cost_tmp;
        dbgCostCheck("omega.cost_tmp", cost_tmp);
      }

      if (grad_cost_omega_yaw(acc, jer, grad_tmp, grad_tmp2, cost_tmp)) {
        grad_a += grad_tmp;
        grad_j += grad_tmp2;
        cost_inner += cost_tmp;
        dbgCostCheck("omega_yaw.cost_tmp", cost_tmp);
      }

      double dur2now = (i + alpha) * mincoOpt_.t(1);
      Eigen::Vector3d car_p = car_p_ + car_v_ * dur2now;

      if (use_perception_) {
        if (pause_debug_) {
          finiteDiffCheckPerception(*this, pos, acc, car_p);
        }
        if (grad_cost_visibility(pos, acc, car_p,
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
      double grad_car_t = grad_tmp3.dot(car_v_);

      gradViola_c = beta0 * grad_p.transpose();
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

  // perception params (optional)
  nh.param("use_perception", use_perception_, false);
  nh.param("rhoPerception", rhoPerception_, 0.0);
  nh.param("perception_dmin", perception_dmin_, 0.0);
  nh.param("perception_dmax", perception_dmax_, 0.0);

  // Gao et al. 2024 Perching Constraints
  nh.param("l_bar", l_bar_, 0.0);
  nh.param("r_bar", r_bar_, 0.0);
  nh.param("h_bar", h_bar_, 0.0);
  nh.param("rhoNu", rhoNu_, 0.0);
  nh.param("rhoCollision", rhoCollision_, 0.0);
  nh.param("rhoTerminalPos", rhoTerminalPos_, 0.0);
  nh.param("rhoTerminalAtt", rhoTerminalAtt_, 0.0);
  nh.param("use_gao_collision_model", use_gao_collision_model_, true);

  nh.param("cam_fx", cam_down_fx_, 390.2439024390244);
  nh.param("cam_fy", cam_down_fy_, 375.0);
  nh.param("cam_cx", cam_down_cx_, 320.0);
  nh.param("cam_cy", cam_down_cy_, 240.0);

  double rpy_roll = 0.0, rpy_pitch = 1.57079632679, rpy_yaw = 0.0;
  nh.param("R_bc_roll", rpy_roll, rpy_roll);
  nh.param("R_bc_pitch", rpy_pitch, rpy_pitch);
  nh.param("R_bc_yaw", rpy_yaw, rpy_yaw);
  Eigen::AngleAxisd Rx(rpy_roll, Eigen::Vector3d::UnitX());
  Eigen::AngleAxisd Ry(rpy_pitch, Eigen::Vector3d::UnitY());
  Eigen::AngleAxisd Rz(rpy_yaw, Eigen::Vector3d::UnitZ());
  q_bc_down_ = (Rz * Ry * Rx);

  nh.param("t_bc_x", t_bc_down_.x(), 0.0);
  nh.param("t_bc_y", t_bc_down_.y(), 0.0);
  nh.param("t_bc_z", t_bc_down_.z(), 0.0);

  // Front camera
  nh.param("cam_front_fx", cam_front_fx_, 390.2439024390244);
  nh.param("cam_front_fy", cam_front_fy_, 375.0);
  nh.param("cam_front_cx", cam_front_cx_, 320.0);
  nh.param("cam_front_cy", cam_front_cy_, 240.0);

  double front_rpy_roll = 0.0, front_rpy_pitch = 0.0, front_rpy_yaw = 0.0;
  nh.param("R_bc_front_roll", front_rpy_roll, front_rpy_roll);
  nh.param("R_bc_front_pitch", front_rpy_pitch, front_rpy_pitch);
  nh.param("R_bc_front_yaw", front_rpy_yaw, front_rpy_yaw);
  Eigen::AngleAxisd Rx_f(front_rpy_roll, Eigen::Vector3d::UnitX());
  Eigen::AngleAxisd Ry_f(front_rpy_pitch, Eigen::Vector3d::UnitY());
  Eigen::AngleAxisd Rz_f(front_rpy_yaw, Eigen::Vector3d::UnitZ());
  q_bc_front_ = (Rz_f * Ry_f * Rx_f);

  nh.param("t_bc_front_x", t_bc_front_.x(), 0.0);
  nh.param("t_bc_front_y", t_bc_front_.y(), 0.0);
  nh.param("t_bc_front_z", t_bc_front_.z(), 0.0);

  nh.param("perception_switch_dist", perception_switch_dist_, 1.0);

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

  // Determine which camera to use
  double dist_h = (pos - car_p).head(2).norm();
  bool use_front = (dist_h > perception_switch_dist_);

  double fx, fy, cx, cy;
  Eigen::Quaterniond q_bc;
  Eigen::Vector3d t_bc;

  if (use_front) {
    fx = cam_front_fx_; fy = cam_front_fy_; cx = cam_front_cx_; cy = cam_front_cy_;
    q_bc = q_bc_front_; t_bc = t_bc_front_;
  } else {
    fx = cam_down_fx_; fy = cam_down_fy_; cx = cam_down_cx_; cy = cam_down_cy_;
    q_bc = q_bc_down_; t_bc = t_bc_down_;
  }

  const Eigen::Vector3d Q_b = R_wb.transpose() * (car_p - pos);
  const Eigen::Vector3d Q_c = q_bc.inverse() * (Q_b - t_bc);

  x_cam = Q_c.x();
  double x = x_cam;
  if (x <= 1e-6) {
    x = 1e-6;
  }
  const double y = Q_c.y();
  const double z = Q_c.z();

  uv_norm.x() = y / x;
  uv_norm.y() = z / x;
  uv_px.x() = fx * uv_norm.x() + cx;
  uv_px.y() = fy * uv_norm.y() + cy;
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
bool TrajOpt::grad_cost_visibility(const Eigen::Vector3d& pos,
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

  // Snapshot runtime-tuned parameters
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

  // 1. Distance Cost (J_dist)
  // J_dist = phi(d_min - ||pc||) + phi(||pc|| - d_max)
  // Here we use squared distance for efficiency and consistency with existing code
  const Eigen::Vector3d dp = (pos - car_p);
  const double d2 = dp.squaredNorm();
  const double dmin2 = perception_dmin * perception_dmin;
  const double dmax2 = perception_dmax * perception_dmax;

  double cost_dist = 0.0;
  double grad_dist = 0.0; // d(J)/d(d2)

  // Lower bound (d < dmin)
  if (d2 < dmin2) {
    double g = 0;
    cost_dist += smoothedL1(dmin2 - d2, g);
    grad_dist += -g;
  }
  // Upper bound (d > dmax)
  if (perception_dmax > 0.0 && d2 > dmax2) {
    double g = 0;
    cost_dist += smoothedL1(d2 - dmax2, g);
    grad_dist += g;
  }

  // 2. FoV Cost (J_fov)
  // Transform target to Camera Frame
  // Approximate body attitude from acceleration
  Eigen::Vector3d thrust_f = acc - g_;
  if (thrust_f.squaredNorm() < 1e-8) return false;
  const Eigen::Vector3d zb = thrust_f.normalized();

  // Construct Body Frame (zb=thrust, xb=forward)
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
  R_wb.col(0) = xb; R_wb.col(1) = yb; R_wb.col(2) = zb;

  // Front Camera Extrinsics
  const Eigen::Quaterniond& q_bc = q_bc_front_;
  const Eigen::Vector3d& t_bc = t_bc_front_;
  const double fx = cam_front_fx_;
  const double fy = cam_front_fy_;
  const double cx = cam_front_cx_;
  const double cy = cam_front_cy_;
  // Assuming image size 640x480 for normalized bounds
  // Normalized bounds: u_n = (u-cx)/fx.
  // If u in [0, 640], u_n in [-cx/fx, (640-cx)/fx]
  // For 640x480, cx=320, cy=240.
  // tan(fov_h/2) approx cx/fx.
  const double tan_half_fov_h = cx / fx; // approx 0.82
  const double tan_half_fov_v = cy / fy; // approx 0.64

  // Target in Camera Frame
  // p_c = R_bc^T * (R_wb^T * (p_t - p_b) - t_bc)
  const Eigen::Vector3d p_b = R_wb.transpose() * (car_p - pos);
  const Eigen::Vector3d p_c = q_bc.inverse() * (p_b - t_bc);

  // Camera Frame Convention: X forward, Y left, Z up (based on existing code)
  // Normalized coordinates: u_n = y/x, v_n = z/x
  double x = p_c.x();
  double y = p_c.y();
  double z = p_c.z();

  // Check if behind camera
  if (x < 0.1) {
      // Penalize being behind camera heavily or handle singularity
      // For now, just clamp x for gradient computation but maybe add penalty
      x = 0.1; 
  }

  double u_n = y / x;
  double v_n = z / x;

  double cost_fov = 0.0;
  double grad_u_n = 0.0;
  double grad_v_n = 0.0;

  // Horizontal FoV
  double pen_h = std::abs(u_n) - tan_half_fov_h;
  if (pen_h > 0) {
      double g = 0;
      cost_fov += smoothedL1(pen_h, g);
      grad_u_n += g * (u_n > 0 ? 1.0 : -1.0);
  }

  // Vertical FoV
  double pen_v = std::abs(v_n) - tan_half_fov_v;
  if (pen_v > 0) {
      double g = 0;
      cost_fov += smoothedL1(pen_v, g);
      grad_v_n += g * (v_n > 0 ? 1.0 : -1.0);
  }

  // 3. Yaw Alignment Cost (J_yaw)
  // J_yaw = (yaw_uav - yaw_lookat)^2
  // yaw_uav is determined by xb (projection on horizontal plane)
  // yaw_lookat is direction to target
  // This is weak constraint, maybe skip for now to avoid complex attitude gradients if not strictly needed.
  // User said "Weak constraint".
  // Given "Don't rewrite whole system", and attitude is derived from thrust, 
  // controlling yaw explicitly via thrust is hard (yaw is free in differentially flat output unless we optimize yaw trajectory).
  // The current system optimizes x,y,z. Yaw is usually decoupled or fixed.
  // If we want to optimize yaw, we need yaw polynomial.
  // The current code seems to optimize x,y,z (3D position).
  // Wait, `mincoOpt_` has `dim_t_ + 3 * dim_p_`. It seems it only optimizes Position.
  // Yaw is likely fixed or determined by velocity/thrust?
  // If yaw is not an optimization variable, we can't optimize J_yaw.
  // So I will skip J_yaw for now.

  // Total Cost
  cost = rhoPerception * (cost_dist + cost_fov);

  // Gradients
  // 1. Distance Gradient
  // d(J_dist)/d(pos) = grad_dist * d(d2)/d(pos) = grad_dist * 2 * (pos - car_p)
  Eigen::Vector3d grad_dist_p = grad_dist * 2.0 * (pos - car_p);
  
  // 2. FoV Gradient
  // d(J_fov)/d(p_c)
  // d(u_n)/dx = -y/x^2, d(u_n)/dy = 1/x, d(u_n)/dz = 0
  // d(v_n)/dx = -z/x^2, d(v_n)/dy = 0,   d(v_n)/dz = 1/x
  double inv_x = 1.0 / x;
  double inv_x2 = inv_x * inv_x;
  Eigen::Vector3d grad_fov_pc;
  grad_fov_pc.x() = grad_u_n * (-y * inv_x2) + grad_v_n * (-z * inv_x2);
  grad_fov_pc.y() = grad_u_n * (inv_x);
  grad_fov_pc.z() = grad_v_n * (inv_x);
  grad_fov_pc *= rhoPerception;

  // Backpropagate FoV gradient to pos and acc
  // p_c = q_bc.inv * (R_wb.T * (car_p - pos) - t_bc)
  // d(p_c)/d(pos) = - q_bc.inv * R_wb.T
  Eigen::Matrix3d R_bc = q_bc.toRotationMatrix();
  Eigen::Vector3d grad_fov_p = - R_wb * R_bc * grad_fov_pc;

  // d(p_c)/d(R_wb) ...
  // We approximate the attitude gradient by considering the dominant term via zb (thrust direction).
  // p_c = q_bc.inv * (Q_b - t_bc)
  // d(J_fov)/dQ_b = (q_bc.inv)^T * d(J_fov)/dp_c = q_bc * grad_fov_pc
  Eigen::Vector3d grad_Q_b = q_bc.toRotationMatrix() * grad_fov_pc;
  
  // Q_b_z = zb.dot(car_p - pos)
  // d(Q_b_z)/dzb = car_p - pos
  // d(J_fov)/dzb approx grad_Q_b.z() * (car_p - pos)
  Eigen::Vector3d grad_zb = grad_Q_b.z() * (car_p - pos);
  
  // Total Gradients
  // Note: grad_fov_p already includes rhoPerception. grad_dist_p does not.
  gradp = rhoPerception * grad_dist_p + grad_fov_p;
  grad_car_p = -gradp;
  
  grada = f_DN(thrust_f).transpose() * grad_zb;
  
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

bool TrajOpt::grad_cost_floor(const Eigen::Vector3d& p,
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
}

// plate: \Epsilon = \left{ x = RBu + c | \norm(u) \leq r \right}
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
bool TrajOpt::grad_cost_perching_collision(const Eigen::Vector3d& pos,
                                           const Eigen::Vector3d& acc,
                                           const Eigen::Vector3d& car_p,
                                           Eigen::Vector3d& gradp,
                                           Eigen::Vector3d& grada,
                                           Eigen::Vector3d& grad_car_p,
                                           double& cost) {
  bool use_gao = false;
  {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    use_gao = use_gao_collision_model_;
  }

  if (use_gao) {
    return grad_cost_perching_collision_gao(pos, acc, car_p, gradp, grada, grad_car_p, cost);
  } else {
    return grad_cost_perching_collision_original(pos, acc, car_p, gradp, grada, grad_car_p, cost);
  }
}

bool TrajOpt::grad_cost_perching_collision_gao(const Eigen::Vector3d& pos,
                                           const Eigen::Vector3d& acc,
                                           const Eigen::Vector3d& car_p,
                                           Eigen::Vector3d& gradp,
                                           Eigen::Vector3d& grada,
                                           Eigen::Vector3d& grad_car_p,
                                           double& cost) {
  if (rhoCollision_ <= 0.0) {
    return false;
  }

  // Distance gating for Down Camera (Perching)
  double dist = (pos - car_p).norm();
  double d_min = 3.0; 
  double d_max = 5.0;
  double w = 0.0;
  double dw_ddist = 0.0;

  if (dist < d_min) {
    w = 1.0;
    dw_ddist = 0.0;
  } else if (dist > d_max) {
    return false;
  } else {
    double h = (dist - d_min) / (d_max - d_min);
    w = 2 * h * h * h - 3 * h * h + 1;
    dw_ddist = (6 * h * h - 6 * h) / (d_max - d_min);
  }

  // Gao et al. 2024 SE(3) Collision Constraint
  // Drone modeled as disk with radius r_bar and height h_bar (offset from CoM along -zb)
  // Platform modeled as half-space n_s^T (p - p_s) <= 0 (if n_s points into platform)
  // OR n_s^T (p - p_s) >= 0 (if n_s points out of platform, i.e. normal)
  
  // Assuming tail_q_v_ is the platform normal n_s pointing OUTWARDS (up).
  // Constraint: Drone must be ABOVE the platform.
  // n_s^T (p_drone_point - p_s) >= 0 for all points on drone disk.
  
  Eigen::Vector3d n_s = tail_q_v_; // Platform normal
  Eigen::Vector3d thrust_f = acc - g_;
  if (thrust_f.squaredNorm() < 1e-6) return false;
  Eigen::Vector3d zb = thrust_f.normalized(); // Body z-axis

  // Distance from drone CoM to platform plane
  // d_com = n_s.dot(pos - car_p);

  // Lowest point of the drone disk (radius r_bar, offset h_bar along zb)
  // p_disk_center = pos - h_bar * zb (assuming disk is below CoM)
  // p_disk_edge = p_disk_center + r_bar * v_radial
  // Worst case distance:
  // d_safe = n_s.dot(pos - car_p) - h_bar * n_s.dot(zb) - r_bar * || n_s x zb ||
  // Note: || n_s x zb || = || n_s - (n_s.dot(zb)) * zb || since n_s is unit vector? No.
  // || n_s x zb || is the magnitude of projection of n_s onto plane perpendicular to zb.
  // Let v_perp = n_s - (n_s.dot(zb)) * zb. Then ||v_perp|| = || n_s x zb ||.
  
  double ns_dot_zb = n_s.dot(zb);
  Eigen::Vector3d v_perp = n_s - ns_dot_zb * zb;
  double v_perp_norm = v_perp.norm();
  
  // Constraint: d_safe >= 0
  // Penalty if d_safe < 0. Let pen = -d_safe.
  // pen = -n_s.dot(pos - car_p) + h_bar * ns_dot_zb + r_bar * v_perp_norm
  
  double pen = -n_s.dot(pos - car_p) + h_bar_ * ns_dot_zb + r_bar_ * v_perp_norm;

  if (pen > 0) {
    double grad_pen = 0;
    double cost_raw = smoothedL1(pen, grad_pen);
    cost_raw *= rhoCollision_;
    grad_pen *= rhoCollision_;

    // Gradients of pen
    // 1. w.r.t pos
    // d(pen)/dp = -n_s
    Eigen::Vector3d gradp_raw = -grad_pen * n_s;

    // 2. w.r.t car_p
    // d(pen)/dcar_p = n_s
    Eigen::Vector3d grad_car_p_raw = grad_pen * n_s;

    // 3. w.r.t zb
    Eigen::Vector3d grad_pen_zb = h_bar_ * n_s;
    if (v_perp_norm > 1e-6) {
        grad_pen_zb -= r_bar_ * (ns_dot_zb / v_perp_norm) * v_perp;
    }

    // 4. w.r.t acc
    Eigen::Vector3d grada_raw = f_DN(thrust_f).transpose() * grad_pen_zb * grad_pen;

    // Apply gating
    cost = w * cost_raw;
    
    Eigen::Vector3d dw_dp = Eigen::Vector3d::Zero();
    if (dist > 1e-3) {
        dw_dp = dw_ddist * (pos - car_p) / dist;
    }
    
    gradp = w * gradp_raw + cost_raw * dw_dp;
    grad_car_p = w * grad_car_p_raw - cost_raw * dw_dp;
    grada = w * grada_raw;

    return true;
  }

  return false;
}

bool TrajOpt::grad_cost_perching_collision_original(const Eigen::Vector3d& pos,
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

  Eigen::Vector3d a_i = -tail_q_v_;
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
  // Gao et al. 2024: pen = -n_s.dot(pos - car_p) + h_bar * n_s.dot(zb) + r_bar * ||v_perp||
  // Here a_i = -n_s.
  // a_i.dot(pos) - b_i = -n_s.dot(pos - car_p)
  // a_i.dot(zb) = -n_s.dot(zb)
  // So we want: ... + h_bar * (-a_i.dot(zb)) ...
  // Current code: ... - (robot_l) * a_i.dot(zb) ... which is + robot_l * (-a_i.dot(zb))
  // So robot_l corresponds to h_bar.
  double pen = a_i.dot(pos) - h_bar_ * a_i.dot(zb) - b_i + r_bar_ * v2_norm;

  if (pen > 0) {
    double grad = 0;
    cost = smoothedL1(pen, grad);
    // gradients: pos, car_p, v2
    gradp = a_i;
    grad_car_p = -a_i;
    Eigen::Vector2d grad_v2 = r_bar_ * v2 / v2_norm;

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

    Eigen::Vector3d grad_zb = pv2_pzb.transpose() * grad_v2 - h_bar_ * a_i;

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

bool TrajOpt::check_collilsion(const Eigen::Vector3d& pos,
                               const Eigen::Vector3d& acc,
                               const Eigen::Vector3d& car_p) {
  bool use_gao = false;
  {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    use_gao = use_gao_collision_model_;
  }

  if (use_gao) {
    return check_collilsion_gao(pos, acc, car_p);
  } else {
    return check_collilsion_original(pos, acc, car_p);
  }
}

bool TrajOpt::check_collilsion_gao(const Eigen::Vector3d& pos,
                               const Eigen::Vector3d& acc,
                               const Eigen::Vector3d& car_p) {
  Eigen::Vector3d n_s = tail_q_v_;
  Eigen::Vector3d thrust_f = acc - g_;
  if (thrust_f.squaredNorm() < 1e-6) return false;
  Eigen::Vector3d zb = thrust_f.normalized();

  double ns_dot_zb = n_s.dot(zb);
  Eigen::Vector3d v_perp = n_s - ns_dot_zb * zb;
  double v_perp_norm = v_perp.norm();
  
  double pen = -n_s.dot(pos - car_p) + h_bar_ * ns_dot_zb + r_bar_ * v_perp_norm;

  return pen > 0;
}

bool TrajOpt::check_collilsion_original(const Eigen::Vector3d& pos,
                               const Eigen::Vector3d& acc,
                               const Eigen::Vector3d& car_p) {
  if ((pos - car_p).norm() > platform_r_) {
    return false;
  }
  static double eps = 1e-6;

  Eigen::Vector3d a_i = -tail_q_v_;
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

}  // namespace traj_opt