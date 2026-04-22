#pragma once
#include <ros/ros.h>
#include <mutex>

#include <geometry_msgs/PointStamped.h>
#include <std_msgs/Bool.h>

#include <chrono>
#include <thread>
#include <vis_utils/vis_utils.hpp>

#include <functional>

#include "minco.hpp"

namespace traj_opt {

using TargetStateFunc = std::function<void(double, Eigen::Vector3d&, Eigen::Vector3d&, Eigen::Vector3d&, double&)>;

class TrajOpt {
 public:
  ros::NodeHandle nh_;
  std::shared_ptr<vis_utils::VisUtils> visPtr_;
  bool pause_debug_ = false;
  // # pieces and # key points
  int N_, K_, dim_t_, dim_p_;
  // weight for time regularization term
  double rhoT_, rhoVt_;
  // collision avoiding and dynamics paramters
  double vmax_, amax_;
  double rhoP_, rhoV_, rhoA_;
  double rhoThrust_, rhoOmega_;
  double rhoPerchingCollision_;
  
  // cone safety envelope penalty
  double rhoCone_ = 0.0;
  double cone_theta_ = 0.5235987756; // 30 deg
  double cone_r0_ = 0.5;
  double logistic_k_ = 2.0;
  double logistic_d_th_ = 3.0;

    // perception (image-space) penalty
    bool use_perception_ = false;
    double rhoPerception_ = 0.0;
    // squared distance gating range [dmin, dmax]
    double perception_dmin_ = 0.0;
    double perception_dmax_ = 0.0;
    // camera intrinsics
    double cam_fx_ = 0.0, cam_fy_ = 0.0, cam_cx_ = 0.0, cam_cy_ = 0.0;
    // body->camera extrinsic
    Eigen::Quaterniond q_bc_{1, 0, 0, 0};
    Eigen::Vector3d t_bc_{0, 0, 0};

  // Funnel Params
  double floor_z_ = 0.4;
  double floor_R_hover_ = 0.2;
  double floor_slope_ = 0.2;
  double floor_z_flight_ = 3.0;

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
  TargetStateFunc target_state_func_;
  Eigen::Vector3d perching_axis_;
  double perching_theta_;

  TrajOpt(ros::NodeHandle& nh);
  ~TrajOpt() {}

  int optimize(const double& delta = 1e-4);
  bool generate_traj(const Eigen::MatrixXd& iniState,
                     const TargetStateFunc& target_state_func,
                     const Eigen::Vector3d& perching_axis,
                     const double& perching_theta,
                     const int& N,
                     Trajectory& traj, 
                     const double& t_replan = -1.0);

  bool feasibleCheck(Trajectory& traj);

  void addTimeIntPenalty(double& cost);

  double dbg_cost_floor_ = 0.0;
  double dbg_cost_v_ = 0.0;
  double dbg_cost_thrust_ = 0.0;
  double dbg_cost_omega_ = 0.0;
  double dbg_cost_omega_yaw_ = 0.0;
  double dbg_cost_perception_ = 0.0;
  double dbg_cost_perching_ = 0.0;
  double dbg_cost_cone_ = 0.0;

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
  bool grad_cost_floor(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& p,
                       Eigen::Vector3d& gradp,
                       double& costp);
  bool grad_cost_perching_collision(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& pos,
                                    const Eigen::Vector3d& acc,
                                    const Eigen::Vector3d& car_p,
                                    Eigen::Vector3d& gradp,
                                    Eigen::Vector3d& grada,
                                    Eigen::Vector3d& grad_car_p,
                                    double& cost);

  bool grad_cost_glide_cone(const Eigen::Vector3d& tail_q_v, 
                            const Eigen::Vector3d& pos,
                            const Eigen::Vector3d& car_p,
                            Eigen::Vector3d& gradp,
                            Eigen::Vector3d& grad_car_p,
                            double& cost);

    bool grad_cost_perception(const Eigen::Vector3d& pos,
                                                        const Eigen::Vector3d& acc,
                                                        const Eigen::Vector3d& car_p,
                                                        Eigen::Vector3d& gradp,
                                                        Eigen::Vector3d& grada,
                                                        Eigen::Vector3d& grad_car_p,
                                                        double& cost);
  bool check_collilsion(const Eigen::Vector3d& tail_q_v, const Eigen::Vector3d& pos,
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

  void updateOptimizationWeights(double rhoT, double rhoP, double rhoV, double rhoA,
                                 double rhoVt, double rhoThrust, double rhoOmega,
                                 double rhoPerchingCollision) {
    // These are read by LBFGS callback which runs in a different thread if optimize() is called async, 
    // but typically optimize() blocks. 
    // If we want to support dynamic reconfigure while it is running, we should use atomic or mutex.
    // Given the structure, we'll just update them. Ideally optimization loop should check a flag or lock.
    rhoT_ = rhoT;
    rhoP_ = rhoP;
    rhoV_ = rhoV;
    rhoA_ = rhoA;
    rhoVt_ = rhoVt;
    rhoThrust_ = rhoThrust;
    rhoOmega_ = rhoOmega;
    rhoPerchingCollision_ = rhoPerchingCollision; // FIX: typo in original code was rhoPerchingCollision_ = rhoPerchingCollision_
  }

  void updatePhysicalParams(int K, double vmax, double amax, double thrust_max, double thrust_min, double omega_max, double omega_yaw_max) {
      K_ = K;
      vmax_ = vmax;
      amax_ = amax;
      thrust_max_ = thrust_max;
      thrust_min_ = thrust_min;
      omega_max_ = omega_max;
      omega_yaw_max_ = omega_yaw_max;
  }

  void updateCameraParams(double fx, double fy, double cx, double cy,
                          const Eigen::Quaterniond& q_bc, const Eigen::Vector3d& t_bc) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    cam_fx_ = fx;
    cam_fy_ = fy;
    cam_cx_ = cx;
    cam_cy_ = cy;
    q_bc_ = q_bc;
    t_bc_ = t_bc;
  }

  void updateVizParams(bool vis, int every_n, const std::string& prefix) {
      vis_perception_ = vis;
      vis_perception_every_n_ = every_n;
      vis_perception_prefix_ = prefix;
  }
  
  void updateFunnelParams(double floor_z, double floor_R_hover, double floor_slope, double floor_z_flight) {
      floor_z_ = floor_z;
      floor_R_hover_ = floor_R_hover;
      floor_slope_ = floor_slope;
      floor_z_flight_ = floor_z_flight;
  }

  void updateConeParams(double rhoCone, double cone_theta, double cone_r0, double logistic_k, double logistic_d_th) {
      rhoCone_ = rhoCone;
      cone_theta_ = cone_theta;
      cone_r0_ = cone_r0;
      logistic_k_ = logistic_k;
      logistic_d_th_ = logistic_d_th;
  }

  void setPauseDebug(bool pause) {
      pause_debug_ = pause;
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