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

static inline bool finiteMat(const Eigen::MatrixXd& m) {
  for (int r = 0; r < m.rows(); ++r) {
    for (int c = 0; c < m.cols(); ++c) {
      if (!std::isfinite(m(r, c))) {
        return false;
      }
    }
  }
  return true;
}

static inline void errOncePerSec(const std::string& tag, const std::string& msg) {
  static ros::Time last(0);
  const ros::Time now = ros::Time::now();
  if ((now - last).toSec() < 1.0) {
    return;
  }
  last = now;
  ROS_ERROR_STREAM(tag << " " << msg);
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

// Perception stats (throttled): helps diagnose line-search failures due to
// projection depth x->0 / behind-camera cases.
static inline void perceptionStatsOncePerSec(const double rhoPerception,
                                            const double x_cam_raw,
                                            const double x_used,
                                            const bool behind_cam,
                                            const bool front_mode,
                                            const double gate,
                                            const double depth_gate,
                                            const double u_norm,
                                            const double v_norm,
                                            const double Fp,
                                            const double x_min_enable,
                                            const double front_weight) {
  static ros::Time last(0);
  static double min_x_raw = std::numeric_limits<double>::infinity();
  static double min_x_used = std::numeric_limits<double>::infinity();
  static double max_uv_abs = 0.0;
  static int behind_cnt = 0;
  static int front_cnt = 0;
  static int proj_cnt = 0;
  static int sample_cnt = 0;

  min_x_raw = std::min(min_x_raw, x_cam_raw);
  min_x_used = std::min(min_x_used, x_used);
  max_uv_abs = std::max(max_uv_abs, std::max(std::abs(u_norm), std::abs(v_norm)));
  behind_cnt += (behind_cam ? 1 : 0);
  front_cnt += (front_mode ? 1 : 0);
  proj_cnt += (front_mode ? 0 : 1);
  sample_cnt += 1;

  const ros::Time now = ros::Time::now();
  if ((now - last).toSec() < 1.0) {
    return;
  }
  last = now;

  ROS_WARN_STREAM("[perception-stats] rho=" << rhoPerception
                                            << " gate=" << gate
                                            << " x_raw=" << x_cam_raw
                                            << " x_used=" << x_used
                                            << " behind=" << (behind_cam ? 1 : 0)
                                            << " front_mode=" << (front_mode ? 1 : 0)
                                            << " depth_gate=" << depth_gate
                                            << " x_min=" << x_min_enable
                                            << " w_front=" << front_weight
                                            << " min_x_raw(1s)=" << min_x_raw
                                            << " min_x_used(1s)=" << min_x_used
                                            << " max|uv_norm|(1s)=" << max_uv_abs
                                            << " behind_cnt(1s)=" << behind_cnt
                                            << " front_cnt(1s)=" << front_cnt
                                            << " proj_cnt(1s)=" << proj_cnt
                                            << " samples(1s)=" << sample_cnt
                                            << " Fp=" << Fp);

  // reset 1s window stats
  min_x_raw = std::numeric_limits<double>::infinity();
  min_x_used = std::numeric_limits<double>::infinity();
  max_uv_abs = 0.0;
  behind_cnt = 0;
  front_cnt = 0;
  proj_cnt = 0;
  sample_cnt = 0;
}

// A smooth depth gate for projection mode.
// - When x_cam_raw <= x_min_enable, projection is near-singular and we prefer
//   the front-space penalty (handled elsewhere).
// - When x_cam_raw >= x_min_enable + band, fully enable projection.
// Returns value in [0,1] with a continuous derivative.
static inline double depthGate01(const double x_cam_raw,
                                 const double x_min_enable,
                                 const double band,
                                 double& dg_dx) {
  const double x0 = std::max(1e-3, x_min_enable);
  const double b = std::max(1e-3, band);

  if (x_cam_raw <= x0) {
    dg_dx = 0.0;
    return 0.0;
  }
  if (x_cam_raw >= x0 + b) {
    dg_dx = 0.0;
    return 1.0;
  }

  const double t = (x_cam_raw - x0) / b;  // in (0,1)
  // Smoothstep: 3t^2 - 2t^3
  const double g = t * t * (3.0 - 2.0 * t);
  // derivative: (6t - 6t^2) * dt/dx
  dg_dx = (6.0 * t - 6.0 * t * t) * (1.0 / b);
  return g;
}

// When the target is not yet centered in the image, descending (reducing altitude)
// typically shrinks the FOV coverage for a forward/down-looking camera model.
// This helper provides a soft penalty that discourages negative vertical velocity
// until the projection error is small enough.
//
// We intentionally implement it as a smooth hinge on v_z < 0:
//   F = w * (max(0, -v_z))^2 * s(uv_err)
// where s(uv_err) is a smooth step from 0 to 1 as uv_err grows.
static inline bool grad_cost_no_descend_until_centered(const Eigen::Vector3d& vel,
                                                       const double u_norm,
                                                       const double v_norm,
                                                       const double uv_thr,
                                                       const double w,
                                                       Eigen::Vector3d& gradv,
                                                       double& cost) {
  gradv.setZero();
  cost = 0.0;
  if (w <= 0.0 || uv_thr <= 0.0) {
    return false;
  }

  const double uv_err = std::sqrt(u_norm * u_norm + v_norm * v_norm);
  // Smooth gate s in [0,1] that becomes 1 when uv_err is larger than uv_thr.
  // Use a local smoothstep to avoid dependency on smoothed01 declaration order.
  double s = 0.0;
  {
    constexpr double band = 0.15;  // uv_norm band for turning on the penalty
    const double t = (uv_err - uv_thr) / std::max(1e-6, band);
    if (t <= 0.0) {
      s = 0.0;
    } else if (t >= 1.0) {
      s = 1.0;
    } else {
      // smoothstep
      s = t * t * (3.0 - 2.0 * t);
    }
  }
  if (s <= 0.0) {
    return false;
  }

  const double vz = vel.z();
  if (vz >= 0.0) {
    return false;
  }

  const double e = -vz; // descending amount
  const double F = e * e;
  cost = w * s * F;

  // dF/dvz = -2 * (-vz) = 2*vz
  gradv.z() = w * s * (2.0 * vz);

  // Note: we ignore ds/d(u,v) here to keep coupling minimal and stable.
  // This term only biases against descent when off-centered.
  return std::isfinite(cost) && gradv.allFinite();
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
  forwardTailV(vt, tailV);

  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_p_ + car_v_ * obj.N_ * dT + tail_q_v_ * obj.robot_l_;
  tailS.col(1) = tailV;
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

  // ===== gnorm split (perception vs other) =====
  // LBFGS gnorm is computed on the gradient vector w.r.t. x.
  // Here we approximate the same by computing the gradient w.r.t. x twice:
  //  - with perception enabled
  //  - with perception disabled
  // Their difference is interpreted as perception's contribution.
  // This is expensive (~2x of addTimeIntPenalty) so we throttle it to 1Hz.
  const bool do_gnorm_split = [&]() {
    static ros::Time last(0);
    const ros::Time now = ros::Time::now();
    if ((now - last).toSec() < 1.0) {
      return false;
    }
    last = now;
    return true;
  }();

  // Snapshot the current minco gradients and cost; we'll restore them.
  const auto gdC_before = obj.mincoOpt_.gdC;
  const double gdT_before = obj.mincoOpt_.gdT;
  const auto gdTail_before = obj.mincoOpt_.gdTail;
  const double cost_before = cost;

  // Always compute the actual objective with the real perception state.
  tic = std::chrono::steady_clock::now();
  obj.addTimeIntPenalty(cost);
  toc = std::chrono::steady_clock::now();
  tictoc_integral_ += (toc - tic).count();

  // Optionally compute split.
  if (do_gnorm_split) {
    // Save the results after the real addTimeIntPenalty (may be perception on or off).
    const auto gdC_after_real = obj.mincoOpt_.gdC;
    const double gdT_after_real = obj.mincoOpt_.gdT;
    const auto gdTail_after_real = obj.mincoOpt_.gdTail;

    const bool use_perc_real = obj.use_perception_;

    // Re-run addTimeIntPenalty with toggled perception, from the exact same starting point.
    obj.mincoOpt_.gdC = gdC_before;
    obj.mincoOpt_.gdT = gdT_before;
    obj.mincoOpt_.gdTail = gdTail_before;
    cost = cost_before;
    obj.use_perception_ = !use_perc_real;
    obj.addTimeIntPenalty(cost);
    const auto gdC_after_toggle = obj.mincoOpt_.gdC;
    const double gdT_after_toggle = obj.mincoOpt_.gdT;
    const auto gdTail_after_toggle = obj.mincoOpt_.gdTail;

    // Restore the real state for the rest of the pipeline.
    obj.use_perception_ = use_perc_real;
    obj.mincoOpt_.gdC = gdC_after_real;
    obj.mincoOpt_.gdT = gdT_after_real;
    obj.mincoOpt_.gdTail = gdTail_after_real;
    cost = cost_before;  // cost will be updated below by calGrads_PT() and tail terms as usual.

    // Convert both gdC sets into gdP/T-space via MINCO.
    // We have to run calGrads_PT() twice; cache and restore in between.
    const auto gdC_base = gdC_before;
    const double gdT_base = gdT_before;
    const auto gdTail_base = gdTail_before;

    struct GradXVec {
      double gradt = 0.0;
      Eigen::MatrixXd gradP;
      double grad_f = 0.0;
      Eigen::Vector2d grad_vt = Eigen::Vector2d::Zero();
    };

    auto evalGradXVecFromGd = [&](const Eigen::MatrixXd& gdC_in,
                                 const double gdT_in,
                                 const Eigen::MatrixXd& gdTail_in) -> GradXVec {
      obj.mincoOpt_.gdC = gdC_in;
      obj.mincoOpt_.gdT = gdT_in;
      obj.mincoOpt_.gdTail = gdTail_in;
      obj.mincoOpt_.calGrads_PT();

      // Build the gradient vector layout consistent with objectiveFunc().
      // - t: gradt = gdT * gdT2t(t)
      // - P: gradP = gdP
      // - tail_f: grad_f from gdTail col(2)
      // - vt: grad_vt from gdTail col(1)
      GradXVec out;
      out.gradt = obj.mincoOpt_.gdT * gdT2t(t);
      out.gradP = obj.mincoOpt_.gdP;

      const Eigen::Vector3d grad_tailV_local = obj.mincoOpt_.gdTail.col(1);
      const double grad_thrust_local = obj.mincoOpt_.gdTail.col(2).dot(tail_q_v_);
      addLayerThrust(tail_f, grad_thrust_local, out.grad_f);

      if (obj.rhoVt_ > -1) {
        out.grad_vt.x() = grad_tailV_local.dot(v_t_x_);
        out.grad_vt.y() = grad_tailV_local.dot(v_t_y_);
        out.grad_vt += obj.rhoVt_ * 2.0 * vt;
      }

      return out;
    };

    auto vecNorm = [&](const GradXVec& g) -> double {
      double sumsq = 0.0;
      sumsq += g.gradt * g.gradt;
      sumsq += g.gradP.squaredNorm();
      sumsq += g.grad_f * g.grad_f;
      sumsq += g.grad_vt.squaredNorm();
      return std::sqrt(sumsq);
    };
    auto vecDot = [&](const GradXVec& a, const GradXVec& b) -> double {
      double dot = 0.0;
      dot += a.gradt * b.gradt;
      dot += (a.gradP.array() * b.gradP.array()).sum();
      dot += a.grad_f * b.grad_f;
      dot += a.grad_vt.dot(b.grad_vt);
      return dot;
    };
    auto vecDiffNorm = [&](const GradXVec& a, const GradXVec& b) -> double {
      double sumsq = 0.0;
      sumsq += (a.gradt - b.gradt) * (a.gradt - b.gradt);
      sumsq += (a.gradP - b.gradP).squaredNorm();
      sumsq += (a.grad_f - b.grad_f) * (a.grad_f - b.grad_f);
      sumsq += (a.grad_vt - b.grad_vt).squaredNorm();
      return std::sqrt(sumsq);
    };

    const GradXVec g_real = evalGradXVecFromGd(gdC_after_real, gdT_after_real, gdTail_after_real);
    const GradXVec g_toggle = evalGradXVecFromGd(gdC_after_toggle, gdT_after_toggle, gdTail_after_toggle);

  const double gnorm_real = vecNorm(g_real);
  const double gnorm_toggle = vecNorm(g_toggle);

  // Perception effect in x-gradient space: g_perc = g_on - g_off.
  // Note: This is the correct *vector* difference. However, "other" is not
  // simply ||g_off|| because snap cost / time cost etc. are present in both.
  // As a practical diagnostic we report:
  //   perc = ||g_perc||
  //   other_orth ≈ sqrt(max(0, ||g_on||^2 - ||g_perc||^2))
  // which corresponds to the orthogonal-residual assumption (cross term small).
  const double gnorm_perc = vecDiffNorm(g_real, g_toggle);
  const double g_other_orth = std::sqrt(std::max(0.0, gnorm_real * gnorm_real - gnorm_perc * gnorm_perc));

  // Quantify cross term between base gradient and perception-induced delta.
  // Define g_off = gradient with perception OFF; g_on = with perception ON.
  // Let g_perc = g_on - g_off.
  const GradXVec g_on = use_perc_real ? g_real : g_toggle;
  const GradXVec g_off = use_perc_real ? g_toggle : g_real;
  GradXVec g_perc_vec;
  g_perc_vec.gradt = g_on.gradt - g_off.gradt;
  g_perc_vec.gradP = g_on.gradP - g_off.gradP;
  g_perc_vec.grad_f = g_on.grad_f - g_off.grad_f;
  g_perc_vec.grad_vt = g_on.grad_vt - g_off.grad_vt;
  const double gnorm_off = use_perc_real ? gnorm_toggle : gnorm_real;
  const double gnorm_on = use_perc_real ? gnorm_real : gnorm_toggle;
  const double dot_off_perc = vecDot(g_off, g_perc_vec);
  const double cos_off_perc = (gnorm_off > 1e-12 && gnorm_perc > 1e-12)
                  ? (dot_off_perc / (gnorm_off * gnorm_perc))
                  : 0.0;

  ROS_WARN_STREAM("[gnorm-split] |g|≈" << gnorm_real
                     << " perc≈" << gnorm_perc
                     << " other≈" << g_other_orth
                     << " (real_perc=" << (use_perc_real ? 1 : 0) << ")"
                     << " (toggle|g|≈" << gnorm_toggle << ")"
                     << " (cos(off,perc)≈" << cos_off_perc << ")");

  // Further decompose: snap-only vs penalty-only (in x-gradient space).
  // We compute:
  //   g_snap: gradient produced by snap cost + tail regularizers (no time-integral penalty)
  //   g_penalty: gradient increment caused by addTimeIntPenalty (in the currently real mode)
  // This helps diagnose if huge gnorm is dominated by snap cost.
  //
  // Implementation detail:
  // - baseline after calGrads_CT() is in gdC/gdT;
  // - calGrads_PT() maps it to gdP.
  //
  // Use the real mode snapshot after addTimeIntPenalty (gd*_after_real) and baseline (gd*_before).
  const GradXVec g_snap = evalGradXVecFromGd(gdC_before, gdT_before, gdTail_before);
  const GradXVec g_total_real = g_real;
  // penalty increment = total_real - snap (vector difference)
  const double gnorm_snap = vecNorm(g_snap);
  const double gnorm_penalty_inc = vecDiffNorm(g_total_real, g_snap);
    GradXVec g_pen_inc;
    g_pen_inc.gradt = g_total_real.gradt - g_snap.gradt;
    g_pen_inc.gradP = g_total_real.gradP - g_snap.gradP;
    g_pen_inc.grad_f = g_total_real.grad_f - g_snap.grad_f;
    g_pen_inc.grad_vt = g_total_real.grad_vt - g_snap.grad_vt;
    const double dot_snap_pen = vecDot(g_snap, g_pen_inc);
  const double cos_snap_pen = (gnorm_snap > 1e-12 && gnorm_penalty_inc > 1e-12)
                  ? (dot_snap_pen / (gnorm_snap * gnorm_penalty_inc))
                  : 0.0;
  ROS_WARN_STREAM("[gnorm-components] |g_total|≈" << gnorm_on
                           << " |g_snap|≈" << gnorm_snap
                           << " |g_pen_inc|≈" << gnorm_penalty_inc
                           << " (cos(snap,pen)≈" << cos_snap_pen << ")");

    auto printBlocks = [&](const char* tag, const GradXVec& g) {
      const double nt = std::abs(g.gradt);
      const double nP = g.gradP.norm();
      const double nf = std::abs(g.grad_f);
      const double nvt = g.grad_vt.norm();
      ROS_WARN_STREAM(tag << " |t|=" << nt
                          << " |P|=" << nP
                          << " |tail_f|=" << nf
                          << " |vt|=" << nvt);
    };
    printBlocks("[gnorm-blocks total]", g_total_real);
    printBlocks("[gnorm-blocks snap ]", g_snap);
    printBlocks("[gnorm-blocks pen  ]", g_pen_inc);

    // Restore to the real gradient state for the rest of this objective evaluation.
    obj.mincoOpt_.gdC = gdC_after_real;
    obj.mincoOpt_.gdT = gdT_after_real;
    obj.mincoOpt_.gdTail = gdTail_after_real;
    // (gdP/gdT will be recomputed below as usual.)
    (void)gdC_base;
    (void)gdT_base;
    (void)gdTail_base;
  }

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

  if (obj.rhoVt_ > -1) {
    grad_vt.x() = grad_tailV.dot(v_t_x_);
    grad_vt.y() = grad_tailV.dot(v_t_y_);
    double vt_sqr = vt.squaredNorm();
    cost += obj.rhoVt_ * vt_sqr;
    grad_vt += obj.rhoVt_ * 2 * vt;
  }

  obj.mincoOpt_.gdT += obj.rhoT_;
  cost += obj.rhoT_ * dT;
  gradt = obj.mincoOpt_.gdT * gdT2t(t);

  gradP = obj.mincoOpt_.gdP;

  // ===== Global finite guard (avoid LBFGSERR_INVALID_FUNCVAL / ret:-1004) =====
  // If cost/grad becomes non-finite anywhere in the chain (including perception),
  // we log (throttled) and return a large penalty with zero gradients.
  auto allFiniteGrad = [&]() -> bool {
    if (!std::isfinite(cost) || !std::isfinite(gradt) || !std::isfinite(grad_f) || !finiteMat(gradP)
        || !(grad_vt.array().isFinite().all())) {
      return false;
    }
    return true;
  };
  if (!allFiniteGrad()) {
    // These values are cheap to compute for context and don't require printing huge matrices.
    const double dT_local = expC2(t);
    const double T_local = obj.N_ * dT_local;
    errOncePerSec("[cost-debug]",
                  std::string("objectiveFunc nonfinite: cost=") + std::to_string(cost)
                      + " gradt=" + std::to_string(gradt)
                      + " grad_f=" + std::to_string(grad_f)
                      + " gradP_finite=" + std::to_string(finiteMat(gradP))
                      + " grad_vt_finite=" + std::to_string(grad_vt.array().isFinite().all())
                      + " t=" + std::to_string(t)
                      + " dT=" + std::to_string(dT_local)
                      + " T=" + std::to_string(T_local)
                      + " gdT=" + std::to_string(obj.mincoOpt_.gdT));

    // Clear gradients to a safe state.
    gradt = 0.0;
    gradP.setZero();
    grad_f = 0.0;
    grad_vt.setZero();
    // Return a large finite penalty so optimizer can recover.
    return 1e9;
  }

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

  // Lightweight iteration telemetry (1Hz): helps diagnose ret:-1004 cases that
  // are NOT caused by NaN/Inf (e.g., line search issues / step too small).
  {
    static ros::Time last(0);
    const ros::Time now = ros::Time::now();
    if ((now - last).toSec() >= 1.0) {
      last = now;
      ROS_WARN_STREAM("[lbfgs-iter] k=" << k << " ls=" << ls
                                        << " fx=" << fx
                                        << " xnorm=" << xnorm
                                        << " gnorm=" << gnorm
                                        << " step=" << step);
    }
  }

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
    } while (max_omega > 1.5 * omega_max_);

    std::vector<double> bvp_durs{T_bvp};
    std::vector<CoefficientMat> bvp_coeffs{coeffMat};
    Trajectory bvp_traj(bvp_durs, bvp_coeffs);
    visPtr_->visualize_traj(bvp_traj, "bvp_traj");
    ROS_INFO_STREAM("Published BVP traj to " << nh_.resolveName("bvp_traj"));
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
  // NOTE: With perception / collision penalties, the gradient norm can get huge
  // and line-search may fail early (ret:-1004 but actually MAXIMUMLINESEARCH).
  // Relaxing these parameters makes the line-search more robust.
  lbfgs_params.min_step = 1e-12;
  lbfgs_params.max_linesearch = 50;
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

  std::cout << "\033[32m>ret: " << opt_ret << "\033[0m";
  std::cout << " (" << lbfgs::lbfgs_strerror(opt_ret) << ")" << std::endl;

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
  forwardTailV(vt, tailV);
  Eigen::MatrixXd tailS(3, 4);
  tailS.col(0) = car_p_ + car_v_ * T + tail_q_v_ * robot_l_;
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

  // ===== Gradient-norm breakdown (1Hz) =====
  // We can't directly access LBFGS's full gradient vector here, but we can
  // accumulate the norm of each penalty's local gradient contribution in the
  // time-integral. This usually correlates strongly with the final gnorm that
  // LBFGS prints, and helps locate which term dominates (e.g., perception vs.
  // thrust/omega/collision).
  struct GradBreakdownAcc {
    double cost_floor = 0.0;
    double cost_vel = 0.0;
    double cost_thrust = 0.0;
    double cost_omega = 0.0;
    double cost_omega_yaw = 0.0;
    double cost_perception = 0.0;
    double cost_no_descend = 0.0;
    double cost_perching_collision = 0.0;

    double g_floor = 0.0;
    double g_vel = 0.0;
    double g_thrust = 0.0;
    double g_omega = 0.0;
    double g_omega_yaw = 0.0;
    double g_perception = 0.0;
    double g_no_descend = 0.0;
    double g_perching_collision = 0.0;

    void reset() { *this = GradBreakdownAcc(); }
  };

  static ros::Time gb_last_print(0);
  static GradBreakdownAcc gb_acc;
  auto gbMaybePrint = [&]() {
    const ros::Time now = ros::Time::now();
    if ((now - gb_last_print).toSec() < 1.0) {
      return;
    }
    gb_last_print = now;
    const double g_sum = gb_acc.g_floor + gb_acc.g_vel + gb_acc.g_thrust + gb_acc.g_omega
                         + gb_acc.g_omega_yaw + gb_acc.g_perception + gb_acc.g_no_descend
                         + gb_acc.g_perching_collision;
    ROS_WARN_STREAM("[grad-breakdown] g_sum≈" << g_sum
                                              << " | floor=" << gb_acc.g_floor
                                              << " vel=" << gb_acc.g_vel
                                              << " thrust=" << gb_acc.g_thrust
                                              << " omega=" << gb_acc.g_omega
                                              << " omega_yaw=" << gb_acc.g_omega_yaw
                                              << " perc=" << gb_acc.g_perception
                                              << " no_desc=" << gb_acc.g_no_descend
                                              << " perch_col=" << gb_acc.g_perching_collision
                                              << " || cost: floor=" << gb_acc.cost_floor
                                              << " vel=" << gb_acc.cost_vel
                                              << " thrust=" << gb_acc.cost_thrust
                                              << " omega=" << gb_acc.cost_omega
                                              << " omega_yaw=" << gb_acc.cost_omega_yaw
                                              << " perc=" << gb_acc.cost_perception
                                              << " no_desc=" << gb_acc.cost_no_descend
                                              << " perch_col=" << gb_acc.cost_perching_collision);
    gb_acc.reset();
  };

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

      // Debug: check vector/matrix finiteness along gradient accumulation chain.
      auto dbgFiniteOnce = [&](const char* stage) {
        // Only log when something is non-finite.
        const bool ok = grad_p.array().isFinite().all() && grad_v.array().isFinite().all()
                        && grad_a.array().isFinite().all() && grad_j.array().isFinite().all()
                        && gradViola_c.array().isFinite().all() && std::isfinite(gradViola_t)
                        && finiteMat(mincoOpt_.gdC) && std::isfinite(mincoOpt_.gdT);
        if (ok) {
          return;
        }
        errOncePerSec("[cost-debug]",
                      std::string("nonfinite-grad at ") + stage
                          + " (piece i=" + std::to_string(i)
                          + ", sample j=" + std::to_string(j)
                          + ", alpha=" + std::to_string(alpha) + ")"
                          + " cost_inner=" + std::to_string(cost_inner)
                          + " grad_p_finite=" + std::to_string(grad_p.array().isFinite().all())
                          + " grad_v_finite=" + std::to_string(grad_v.array().isFinite().all())
                          + " grad_a_finite=" + std::to_string(grad_a.array().isFinite().all())
                          + " grad_j_finite=" + std::to_string(grad_j.array().isFinite().all())
                          + " gradViola_c_finite=" + std::to_string(gradViola_c.array().isFinite().all())
                          + " gradViola_t_finite=" + std::to_string(std::isfinite(gradViola_t))
                          + " gdC_finite=" + std::to_string(finiteMat(mincoOpt_.gdC))
                          + " gdT=" + std::to_string(mincoOpt_.gdT));
      };

      // Per-sample: accumulate gradient contribution norm for each term.
      // NOTE: grad_tmp/grad_tmp2 may be reused by subsequent terms, so we must
      // capture copies before they are overwritten.
      auto gbAccumulate = [&](double& g_bucket, double& c_bucket,
                              const Eigen::Vector3d& gp_local,
                              const Eigen::Vector3d& gv_local,
                              const Eigen::Vector3d& ga_local,
                              const Eigen::Vector3d& gj_local,
                              const double c_local) {
        const double g_local = std::sqrt(gp_local.squaredNorm() + gv_local.squaredNorm()
                                         + ga_local.squaredNorm() + gj_local.squaredNorm());
        if (std::isfinite(g_local)) {
          // Match integration scaling roughly: we count the same omg*step used
          // by gdC/gdT accumulation, so the 1Hz number is comparable across runs.
          g_bucket += (omg * step) * g_local;
        }
        if (std::isfinite(c_local)) {
          c_bucket += (omg * step) * c_local;
        }
      };

      if (grad_cost_floor(pos, grad_tmp, cost_tmp)) {
        grad_p += grad_tmp;
        cost_inner += cost_tmp;
        dbgCostCheck("floor.cost_tmp", cost_tmp);

        gbAccumulate(gb_acc.g_floor, gb_acc.cost_floor,
                     grad_tmp, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                     cost_tmp);
      }

      if (grad_cost_v(vel, grad_tmp, cost_tmp)) {
        grad_v += grad_tmp;
        cost_inner += cost_tmp;
        dbgCostCheck("vel.cost_tmp", cost_tmp);

        gbAccumulate(gb_acc.g_vel, gb_acc.cost_vel,
                     Eigen::Vector3d::Zero(), grad_tmp, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                     cost_tmp);
      }

      if (grad_cost_thrust(acc, grad_tmp, cost_tmp)) {
        grad_a += grad_tmp;
        cost_inner += cost_tmp;
        dbgCostCheck("thrust.cost_tmp", cost_tmp);

        gbAccumulate(gb_acc.g_thrust, gb_acc.cost_thrust,
                     Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), grad_tmp, Eigen::Vector3d::Zero(),
                     cost_tmp);
      }

      if (grad_cost_omega(acc, jer, grad_tmp, grad_tmp2, cost_tmp)) {
        grad_a += grad_tmp;
        grad_j += grad_tmp2;
        cost_inner += cost_tmp;
        dbgCostCheck("omega.cost_tmp", cost_tmp);

        gbAccumulate(gb_acc.g_omega, gb_acc.cost_omega,
                     Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), grad_tmp, grad_tmp2,
                     cost_tmp);
      }

      if (grad_cost_omega_yaw(acc, jer, grad_tmp, grad_tmp2, cost_tmp)) {
        grad_a += grad_tmp;
        grad_j += grad_tmp2;
        cost_inner += cost_tmp;
        dbgCostCheck("omega_yaw.cost_tmp", cost_tmp);

        gbAccumulate(gb_acc.g_omega_yaw, gb_acc.cost_omega_yaw,
                     Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), grad_tmp, grad_tmp2,
                     cost_tmp);
      }

      double dur2now = (i + alpha) * mincoOpt_.t(1);
      Eigen::Vector3d car_p = car_p_ + car_v_ * dur2now;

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
          dbgCostCheck("perception.cost_tmp", cost_tmp);

          gbAccumulate(gb_acc.g_perception, gb_acc.cost_perception,
                       grad_tmp, Eigen::Vector3d::Zero(), grad_tmp2, Eigen::Vector3d::Zero(),
                       cost_tmp);
        }

        // Heuristic: prioritize centering before descending.
        // If the target is still off-center in uv_norm domain, discourage v_z < 0.
        // This prevents the optimizer from first dropping altitude (shrinking FOV)
        // instead of turning/centering the target.
        //
        // Tunables (kept local for now):
        // - uv_thr: if uv_err <= uv_thr, consider centered and allow descent
        // - w: penalty weight (effective value roughly comparable to other velocity penalties)
        {
          Eigen::Vector2d uv_norm, uv_px;
          double x_cam = 0.0;
          const bool ok = projectTargetToUvNorm(pos, acc, car_p, uv_norm, uv_px, x_cam);
          if (ok && x_cam > 0.0) {
            Eigen::Vector3d gradv_bias;
            double cost_bias = 0.0;
            double uv_thr = 0.25;
            double w = 200.0;
            {
              std::lock_guard<std::mutex> lk(tuning_mtx_);
              uv_thr = perception_no_descend_uv_thr_;
              w = perception_no_descend_w_;
            }
            if (grad_cost_no_descend_until_centered(vel, uv_norm.x(), uv_norm.y(), uv_thr, w,
                                                    gradv_bias, cost_bias)) {
              grad_v += gradv_bias;
              cost_inner += cost_bias;
              dbgCostCheck("perception.no_descend.cost_tmp", cost_bias);

              gbAccumulate(gb_acc.g_no_descend, gb_acc.cost_no_descend,
                           Eigen::Vector3d::Zero(), gradv_bias, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                           cost_bias);
            }
          }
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

        gbAccumulate(gb_acc.g_perching_collision, gb_acc.cost_perching_collision,
                     grad_tmp, Eigen::Vector3d::Zero(), grad_tmp2, Eigen::Vector3d::Zero(),
                     cost_tmp);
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

  dbgFiniteOnce("before-accumulate");

      mincoOpt_.gdC.block<8, 3>(i * 8, 0) += omg * step * gradViola_c;
      mincoOpt_.gdT += omg * (cost_inner / K_ + alpha * step * gradViola_t);
      mincoOpt_.gdT += i * omg * step * grad_car_t;
      cost += omg * step * cost_inner;

  dbgFiniteOnce("after-accumulate");

      dbgCostCheck("cost_inner", cost_inner);
      dbgCostCheck("cost_total", cost);

      // Print once per second, but only after we've accumulated at least one
      // sample in this call.
      gbMaybePrint();
    }
    s1 += step;
  }
}

TrajOpt::TrajOpt(ros::NodeHandle& nh) {
  // Always print a build stamp so we can confirm the running process has loaded
  // the newly compiled traj_opt library (important for nodelet-based debugging).
  ROS_WARN_STREAM("[traj_opt] TrajOpt ctor build stamp: " << __DATE__ << " " << __TIME__
                                                           << " (" << __FILE__ << ")");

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
  double perception_x_min_enable = 0.2;
  double perception_front_weight = 1.0;
  double perception_depth_band = 0.3;
  double perception_no_descend_uv_thr = 0.25;
  double perception_no_descend_w = 200.0;
  double perception_robust_delta = 1.0;
  {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    rhoPerception = rhoPerception_;
    perception_dmin = perception_dmin_;
    perception_dmax = perception_dmax_;
    perception_x_min_enable = perception_x_min_enable_;
    perception_front_weight = perception_front_weight_;
    perception_depth_band = perception_depth_band_;
    perception_no_descend_uv_thr = perception_no_descend_uv_thr_;
    perception_no_descend_w = perception_no_descend_w_;
    perception_robust_delta = perception_robust_delta_;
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
  const double x_cam_raw = x;
  const bool behind_cam = (x_cam_raw <= 0.0);

  // Depth gating: when x is too small/negative, projection u=y/x becomes unstable.
  // In that case, we replace the projection-centering cost with a smooth
  // "push-to-front" penalty that encourages x_cam_raw >= x_min.
  // NOTE: keep it smooth to help L-BFGS line search.
  const double x_min = std::max(1e-3, perception_x_min_enable);
  if (x_cam_raw < x_min) {
    // J_front = rho * w_front * (x_min - x)^2
    const double e = (x_min - x_cam_raw);
    const double F_front = e * e;
    cost = rhoPerception * perception_front_weight * gate * F_front;

    // dF/dx = -2*(x_min - x)
    const double dFdx = -2.0 * e;
    // dcost/dx = rho*w*gate*dFdx
    const double dJdx = rhoPerception * perception_front_weight * gate * dFdx;

    // x == Qc.x. Backprop to Qb: Qc = R_cb*(Qb - t_bc)
    const Eigen::Matrix3d R_cb = q_bc_.inverse().toRotationMatrix();
    Eigen::Vector3d dJ_dQc(0.0, 0.0, 0.0);
    dJ_dQc.x() = dJdx;
    const Eigen::Vector3d dJ_dQb = R_cb.transpose() * dJ_dQc;
    const Eigen::Vector3d dJ_dpw = -R_wb * dJ_dQb;
    const Eigen::Vector3d dJ_dow = R_wb * dJ_dQb;

    // gate depends on distance only
    const double dgate_dd2 = (gmin * Le_max) + (Le_min * gmax * (-1.0));
    const Eigen::Vector3d dd2_dpos = 2.0 * (pos - car_p);
    const Eigen::Vector3d dd2_dcar = -dd2_dpos;

    gradp = dJ_dpw + (rhoPerception * perception_front_weight) * (F_front * dgate_dd2 * dd2_dpos);
    grad_car_p = dJ_dow + (rhoPerception * perception_front_weight) * (F_front * dgate_dd2 * dd2_dcar);

    // Attitude gradient: same simplified propagation via zb (only z component)
    const Eigen::Vector3d s_w = (o_w - p_w);
    const double dJ_dQb_z = dJ_dQb.z();
    Eigen::Vector3d dJ_dzb = dJ_dQb_z * s_w;
    grada = f_DN(thrust_f).transpose() * dJ_dzb;

    // Stats/debug: treat u/v as 0 because projection is disabled in this mode.
    // Note: behind_cam must reflect the real sign of x_cam_raw.
    perceptionStatsOncePerSec(rhoPerception,
                              x_cam_raw,
                              x_cam_raw,
                              behind_cam,
                              true,
                              gate,
                              0.0,
                              0.0,
                              0.0,
                              F_front,
                              x_min,
                              perception_front_weight);

    if (!gradp.allFinite() || !grada.allFinite() || !grad_car_p.allFinite() || !std::isfinite(cost)) {
      dbgPrintOncePerSecPerception("nonfinite-front", pos, acc, car_p, d2, gate, F_front, Q_c, 0.0, 0.0, thrust_f.norm());
      gradp.setZero();
      grada.setZero();
      grad_car_p.setZero();
      cost = 0.0;
      return false;
    }
    return true;
  }

  // Projection mode: x is safe enough.
  // We still keep a minimal clamp for numeric safety, but **do not** want the
  // clamp to create a hard kink around x ~ 0. Instead, we use a depth gate that
  // smoothly turns on the projection term across a small band above x_min.
  const double x_safe = std::max(1e-3, x);

  double depth_dgdx = 0.0;
  const double depth_band = std::max(1e-3, perception_depth_band);
  const double depth_gate = depthGate01(x_cam_raw, x_min, depth_band, depth_dgdx);

  // Additional front-halfspace gate: make sure projection term contributes
  // nothing when the target is behind camera (x<=0), and turns on smoothly.
  double front_dgdx = 0.0;
  const double front_gate = depthGate01(x_cam_raw, 0.0 /*x0*/, depth_band, front_dgdx);
  const double proj_gate = depth_gate * front_gate;

  // Use uv_norm domain for perception cost to keep scale O(1).
  // u = y/x, v = z/x (normalized image plane with center at origin)
  const double u0 = (y / x_safe);
  const double v0 = (z / x_safe);

  // Smooth saturation to avoid extreme uv leading to huge gradients.
  // When |u| >> u_sat, tanh clamps it and du_s/du decays to 0.
  constexpr double uv_sat = 3.0;  // ~ a bit outside typical FOV bounds
  const double u = std::tanh(u0 / uv_sat) * uv_sat;
  const double v = std::tanh(v0 / uv_sat) * uv_sat;
  const double du_du0 = 1.0 - std::tanh(u0 / uv_sat) * std::tanh(u0 / uv_sat);
  const double dv_dv0 = 1.0 - std::tanh(v0 / uv_sat) * std::tanh(v0 / uv_sat);

  const double Fp_raw = u * u + v * v;

  // Robustify the projection error using Pseudo-Huber on r = ||uv||.
  // L(r) = delta^2 (sqrt(1 + (r/delta)^2) - 1)
  // For small r: ~0.5 r^2 (L2). For large r: ~delta*r (bounded slope in r).
  const double delta = std::max(1e-3, perception_robust_delta);
  const double r = std::sqrt(std::max(0.0, Fp_raw));
  const double s = std::sqrt(1.0 + (r * r) / (delta * delta));
  const double L_raw = delta * delta * (s - 1.0);

  // Smoothly down-weight projection term near the depth threshold.
  const double Fp = proj_gate * L_raw;

  // Proper chain to keep delta scaling correct:
  // dL/dr = r / sqrt(1 + r^2/delta^2) = r / s
  // dL/dFp_raw = dL/dr * dr/dFp_raw = (r/s) * (1/(2r)) = 1/(2s)
  // NOTE: The expression is the same, but we explicitly compute via dL/dr to
  //       avoid any future algebra mistakes when changing loss type.
  const double dL_dr = (r > 1e-12) ? (r / s) : 0.0;
  const double dL_dFpRaw = (r > 1e-12) ? (0.5 * dL_dr / r) : 0.5;  // limit r->0 is 0.5

  // Extra stats to debug possible x->0 / behind-camera induced non-smoothness.
  // uv_norm here is w.r.t. normalized image plane (before intrinsics).
  perceptionStatsOncePerSec(rhoPerception,
                            x_cam_raw,
                            x,
                            behind_cam,
                            false,
                            gate,
                            proj_gate,
                            u,
                            v,
                            Fp,
                            x_min,
                            perception_front_weight);

  // NOTE: These two parameters are used in addTimeIntPenalty() as well, but we
  // snapshot them here so they show up in debugging when needed.
  (void)perception_no_descend_uv_thr;
  (void)perception_no_descend_w;

  if (!finite3(Q_c) || !std::isfinite(x) || !std::isfinite(u) || !std::isfinite(v) || !std::isfinite(Fp)) {
    dbgPrintOncePerSecPerception("nonfinite-projection", pos, acc, car_p, d2, gate, Fp, Q_c, u, v, thrust_f.norm());
    errOncePerSec("[perception-debug]",
                  std::string("snap rho=") + std::to_string(rhoPerception)
                      + " dmin=" + std::to_string(perception_dmin)
                      + " dmax=" + std::to_string(perception_dmax)
                      + " x_cam_raw=" + std::to_string(x_cam_raw)
                      + " x_used=" + std::to_string(x)
                      + " behind_cam=" + std::to_string(behind_cam));
    return false;
  }

  // Jp = rho * gate * robust(Fp_raw)
  cost = rhoPerception * gate * Fp;
  // ROS_INFO("perception cost: gate=%.6f, Fp=%.6f, total=%.6f", gate, Fp, cost);
  if (!std::isfinite(cost)) {
    dbgPrintOncePerSecPerception("nonfinite-cost", pos, acc, car_p, d2, gate, Fp, Q_c, u, v, thrust_f.norm());
    errOncePerSec("[perception-debug]",
                  std::string("snap rho=") + std::to_string(rhoPerception)
                      + " dmin=" + std::to_string(perception_dmin)
                      + " dmax=" + std::to_string(perception_dmax)
                      + " x_cam_raw=" + std::to_string(x_cam_raw)
                      + " x_used=" + std::to_string(x)
                      + " behind_cam=" + std::to_string(behind_cam));
    return false;
  }

  // Gradients
  // Derivatives of Fp_raw = u^2+v^2
  const double dFpRaw_du0 = 2.0 * u * du_du0;
  const double dFpRaw_dv0 = 2.0 * v * dv_dv0;

  // du/d(x,y,z)
  // u = y/x
  // v = z/x
  // dFp_raw/dQc for u=y/x_safe, v=z/x_safe
  Eigen::Vector3d dFpRaw_dQc;
  dFpRaw_dQc.x() = dFpRaw_du0 * (-y / (x_safe * x_safe)) + dFpRaw_dv0 * (-z / (x_safe * x_safe));
  dFpRaw_dQc.y() = dFpRaw_du0 * (1.0 / x_safe);
  dFpRaw_dQc.z() = dFpRaw_dv0 * (1.0 / x_safe);

  // Chain: Fp = proj_gate * L_raw(Fp_raw), proj_gate = depth_gate(x) * front_gate(x)
  // dFp/dQc = proj_gate * dL/dFp_raw * dFp_raw/dQc + d(proj_gate)/dx * L_raw
  Eigen::Vector3d dFp_dQc = proj_gate * dL_dFpRaw * dFpRaw_dQc;
  const double dproj_dx = depth_dgdx * front_gate + front_dgdx * depth_gate;
  dFp_dQc.x() += dproj_dx * L_raw;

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
  //    => dQb = (dR_wb^T) * s, where s = (o_w - p_w)
  // For our simplified yaw-fixed construction, we approximate only the dependence through zb
  // by treating xb,yb as locally constant.
  // Then R_wb^T * s has components: [ xb·s, yb·s, zb·s ]. Only the third depends on zb.
  const Eigen::Vector3d s_w = (o_w - p_w);
  // dQb/dzb ≈ [0, 0, s_w]^T
  // so dFp/dzb ≈ dFp/dQb_z * s_w
  const double dFp_dQb_z = dFp_dQb.z();
  Eigen::Vector3d dFp_dzb = dFp_dQb_z * s_w;

  // Also gate depends on distance only, so no attitude term from gate in this simplified model.
  Eigen::Vector3d dJ_dzb = rho * gate * dFp_dzb;

  // Backprop: zb = normalize(thrust_f), thrust_f = acc - g
  // dJ/dacc = (d zb / d thrust_f)^T * dJ/dzb
  grada = f_DN(thrust_f).transpose() * dJ_dzb;

  if (!gradp.allFinite() || !grada.allFinite() || !grad_car_p.allFinite()) {
    // Prevent LBFGSERR_INVALID_FUNCVAL
    dbgPrintOncePerSecPerception("nonfinite-grad", pos, acc, car_p, d2, gate, Fp, Q_c, u, v, thrust_f.norm());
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

bool TrajOpt::check_collilsion(const Eigen::Vector3d& pos,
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