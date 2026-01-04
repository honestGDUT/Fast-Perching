#pragma once
#include <ros/ros.h>

#include <mutex>

#include <geometry_msgs/PointStamped.h>
#include <std_msgs/Bool.h>

#include <chrono>
#include <thread>
#include <vis_utils/vis_utils.hpp>

#include "minco.hpp"

namespace traj_opt {

class TrajOpt {
 public:
  ros::NodeHandle nh_;
  std::shared_ptr<vis_utils::VisUtils> visPtr_;
  bool pause_debug_ = false;
  // # pieces and # key points
  int N_, K_, dim_t_, dim_p_;
  // weight for time regularization term
  double rhoT_, rhoVt_;
  // Weight for MINCO snap (energy) cost. This scales BOTH cost and gradients
  // of getTrajSnapCost()/calGrads_CT chain so that |gradP| can be tuned.
  double rhoSnap_ = 1.0;
  // collision avoiding and dynamics paramters
  double vmax_, amax_;
  double rhoP_, rhoV_, rhoA_;
  double rhoThrust_, rhoOmega_;
  double rhoPerchingCollision_;
    // perception (image-space) penalty
    bool use_perception_ = false;
    double rhoPerception_ = 0.0;
    // squared distance gating range [dmin, dmax]
    double perception_dmin_ = 0.0;
    double perception_dmax_ = 0.0;
  // depth gating for perception projection (camera x axis)
  // When x_cam_raw is too small/negative, projection becomes unstable.
  // We switch to a smooth "push-to-front" penalty.
  double perception_x_min_enable_ = 0.2;
  double perception_front_weight_ = 1.0;

  // projection depth gate smooth band (meters)
  double perception_depth_band_ = 0.3;

  // Heuristic: discourage descending until the target is roughly centered in uv_norm.
  // When uv_err > no_descend_uv_thr, we penalize v_z < 0 with weight no_descend_w.
  double perception_no_descend_uv_thr_ = 0.25;
  double perception_no_descend_w_ = 200.0;

  // Robust loss scale for perception projection error (uv_norm).
  // Used by Pseudo-Huber on r = ||uv||. Larger -> closer to L2, smaller -> more robust.
  double perception_robust_delta_ = 1.0;
    // camera intrinsics
    double cam_fx_ = 0.0, cam_fy_ = 0.0, cam_cx_ = 0.0, cam_cy_ = 0.0;
    // body->camera extrinsic
    Eigen::Quaterniond q_bc_{1, 0, 0, 0};
    Eigen::Vector3d t_bc_{0, 0, 0};

  // Protect runtime-updated tuning parameters.
  mutable std::mutex tuning_mtx_;
  // landing parameters
  double v_plus_, robot_l_, robot_r_, platform_r_;
  // SE3 dynamic limitation parameters
  double thrust_max_, thrust_min_;
  double omega_max_, omega_yaw_max_;
  // MINCO Optimizer
  minco::MINCO_S4_Uniform mincoOpt_;
  Eigen::MatrixXd initS_;
  // duration of each piece of the trajectory
  Eigen::VectorXd t_;
  double* x_;

  std::vector<Eigen::Vector3d> tracking_ps_;
  std::vector<Eigen::Vector3d> tracking_visible_ps_;
  std::vector<double> tracking_thetas_;

  // perception visualization (optional)
  bool vis_perception_ = false;
  int vis_perception_every_n_ = 10;
  std::string vis_perception_prefix_ = "perception";
  ros::Time last_vis_perception_stamp_;

 public:
  TrajOpt(ros::NodeHandle& nh);
  ~TrajOpt() {}

  int optimize(const double& delta = 1e-4);
  bool generate_traj(const Eigen::MatrixXd& iniState,
                     const Eigen::Vector3d& car_p,
                     const Eigen::Vector3d& car_v,
                     const Eigen::Quaterniond& land_q,
                     const int& N,
                     Trajectory& traj, 
                     const double& t_replan = -1.0);

  bool feasibleCheck(Trajectory& traj);

  void addTimeIntPenalty(double& cost);
  bool grad_cost_v(const Eigen::Vector3d& v,
                   Eigen::Vector3d& gradv,
                   double& costv);
  bool grad_cost_thrust(const Eigen::Vector3d& a,
                        Eigen::Vector3d& grada,
                        double& costa);
  bool grad_cost_omega(const Eigen::Vector3d& a,
                       const Eigen::Vector3d& j,
                       Eigen::Vector3d& grada,
                       Eigen::Vector3d& gradj,
                       double& cost);
  bool grad_cost_omega_yaw(const Eigen::Vector3d& a,
                           const Eigen::Vector3d& j,
                           Eigen::Vector3d& grada,
                           Eigen::Vector3d& gradj,
                           double& cost);
  bool grad_cost_floor(const Eigen::Vector3d& p,
                       Eigen::Vector3d& gradp,
                       double& costp);
  bool grad_cost_perching_collision(const Eigen::Vector3d& pos,
                                    const Eigen::Vector3d& acc,
                                    const Eigen::Vector3d& car_p,
                                    Eigen::Vector3d& gradp,
                                    Eigen::Vector3d& grada,
                                    Eigen::Vector3d& grad_car_p,
                                    double& cost);

    bool grad_cost_perception(const Eigen::Vector3d& pos,
                                                        const Eigen::Vector3d& acc,
                                                        const Eigen::Vector3d& car_p,
                                                        Eigen::Vector3d& gradp,
                                                        Eigen::Vector3d& grada,
                                                        Eigen::Vector3d& grad_car_p,
                                                        double& cost);
  bool check_collilsion(const Eigen::Vector3d& pos,
                        const Eigen::Vector3d& acc,
                        const Eigen::Vector3d& car_p);

  // Runtime tuning (used by dynamic_reconfigure).
  // Thread-safe: acquires a mutex and updates internal cached parameters.
  void updatePerceptionParams(const double rhoPerception,
                              const double perception_dmin,
                              const double perception_dmax) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    rhoPerception_ = rhoPerception;
    perception_dmin_ = perception_dmin;
    perception_dmax_ = perception_dmax;
  }

  void setUsePerception(const bool use_perception) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    use_perception_ = use_perception;
  }

  bool getUsePerception() const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    return use_perception_;
  }

  void getPerceptionParams(double& rhoPerception,
                           double& perception_dmin,
                           double& perception_dmax) const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    rhoPerception = rhoPerception_;
    perception_dmin = perception_dmin_;
    perception_dmax = perception_dmax_;
  }

  void updatePerceptionDepthParams(const double x_min_enable,
                                   const double front_weight) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    perception_x_min_enable_ = x_min_enable;
    perception_front_weight_ = front_weight;
  }

  void getPerceptionDepthParams(double& x_min_enable,
                                double& front_weight) const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    x_min_enable = perception_x_min_enable_;
    front_weight = perception_front_weight_;
  }

  void updatePerceptionCenteringPolicy(const double no_descend_uv_thr,
                                       const double no_descend_w) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    perception_no_descend_uv_thr_ = no_descend_uv_thr;
    perception_no_descend_w_ = no_descend_w;
  }

  void getPerceptionCenteringPolicy(double& no_descend_uv_thr,
                                    double& no_descend_w) const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    no_descend_uv_thr = perception_no_descend_uv_thr_;
    no_descend_w = perception_no_descend_w_;
  }

  void updatePerceptionDepthBand(const double depth_band) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    perception_depth_band_ = depth_band;
  }

  double getPerceptionDepthBand() const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    return perception_depth_band_;
  }

  void updatePerceptionRobustDelta(const double delta) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    perception_robust_delta_ = delta;
  }

  double getPerceptionRobustDelta() const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    return perception_robust_delta_;
  }

  // Runtime tuning for optimization weights (penalty coefficients).
  // NOTE: some of these weights are used inside addTimeIntPenalty() and other
  //       cost terms. We protect updates with tuning_mtx_ to avoid race with the
  //       optimizer thread.
  void updateWeights(const double rhoT,
                     const double rhoP,
                     const double rhoV,
                     const double rhoA,
                     const double rhoVt,
                     const double rhoThrust,
                     const double rhoOmega,
                     const double rhoPerchingCollision) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    rhoT_ = rhoT;
    rhoP_ = rhoP;
    rhoV_ = rhoV;
    rhoA_ = rhoA;
    rhoVt_ = rhoVt;
    rhoThrust_ = rhoThrust;
    rhoOmega_ = rhoOmega;
    rhoPerchingCollision_ = rhoPerchingCollision;
  }

  // Runtime tuning for snap cost weight.
  void updateRhoSnap(const double rhoSnap) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    rhoSnap_ = rhoSnap;
  }

  double getRhoSnap() const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    return rhoSnap_;
  }

  void getWeights(double& rhoT,
                  double& rhoP,
                  double& rhoV,
                  double& rhoA,
                  double& rhoVt,
                  double& rhoThrust,
                  double& rhoOmega,
                  double& rhoPerchingCollision) const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    rhoT = rhoT_;
    rhoP = rhoP_;
    rhoV = rhoV_;
    rhoA = rhoA_;
    rhoVt = rhoVt_;
    rhoThrust = rhoThrust_;
    rhoOmega = rhoOmega_;
    rhoPerchingCollision = rhoPerchingCollision_;
  }

 private:
  void publishPerceptionViz(const Eigen::Vector3d& pos,
                            const Eigen::Vector3d& acc,
                            const Eigen::Vector3d& car_p,
                            const bool in_fov_guess);
  bool projectTargetToUvNorm(const Eigen::Vector3d& pos,
                             const Eigen::Vector3d& acc,
                             const Eigen::Vector3d& car_p,
                             Eigen::Vector2d& uv_norm,
                             Eigen::Vector2d& uv_px,
                             double& x_cam) const;
};

}  // namespace traj_opt