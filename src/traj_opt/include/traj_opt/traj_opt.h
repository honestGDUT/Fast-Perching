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
    // Gao et al. 2024 Perching Constraints
    double l_bar_ = 0.0; // Terminal position offset
    double r_bar_ = 0.0; // Drone bottom disk radius
    double h_bar_ = 0.0; // Drone bottom disk height
    double rhoNu_ = 0.0; // Terminal tangential velocity penalty
    double rhoCollision_ = 0.0; // SE(3) collision penalty
    double rhoTerminalPos_ = 0.0; // Terminal position penalty
    double rhoTerminalAtt_ = 0.0; // Terminal attitude penalty
    bool use_gao_collision_model_ = true; // Switch for collision model

    // camera intrinsics (Downward)
    double cam_down_fx_ = 0.0, cam_down_fy_ = 0.0, cam_down_cx_ = 0.0, cam_down_cy_ = 0.0;
    // body->camera extrinsic (Downward)
    Eigen::Quaterniond q_bc_down_{1, 0, 0, 0};
    Eigen::Vector3d t_bc_down_{0, 0, 0};

    // camera intrinsics (Front)
    double cam_front_fx_ = 0.0, cam_front_fy_ = 0.0, cam_front_cx_ = 0.0, cam_front_cy_ = 0.0;
    // body->camera extrinsic (Front)
    Eigen::Quaterniond q_bc_front_{1, 0, 0, 0};
    Eigen::Vector3d t_bc_front_{0, 0, 0};

    // Perception switch threshold (horizontal distance)
    double perception_switch_dist_ = 1.0;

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
  bool grad_cost_perching_collision_gao(const Eigen::Vector3d& pos,
                                        const Eigen::Vector3d& acc,
                                        const Eigen::Vector3d& car_p,
                                        Eigen::Vector3d& gradp,
                                        Eigen::Vector3d& grada,
                                        Eigen::Vector3d& grad_car_p,
                                        double& cost);
  bool grad_cost_perching_collision_original(const Eigen::Vector3d& pos,
                                             const Eigen::Vector3d& acc,
                                             const Eigen::Vector3d& car_p,
                                             Eigen::Vector3d& gradp,
                                             Eigen::Vector3d& grada,
                                             Eigen::Vector3d& grad_car_p,
                                             double& cost);

  bool grad_cost_visibility(const Eigen::Vector3d& pos,
                            const Eigen::Vector3d& acc,
                            const Eigen::Vector3d& car_p,
                            Eigen::Vector3d& gradp,
                            Eigen::Vector3d& grada,
                            Eigen::Vector3d& grad_car_p,
                            double& cost);
  bool check_collilsion(const Eigen::Vector3d& pos,
                        const Eigen::Vector3d& acc,
                        const Eigen::Vector3d& car_p);
  bool check_collilsion_gao(const Eigen::Vector3d& pos,
                            const Eigen::Vector3d& acc,
                            const Eigen::Vector3d& car_p);
  bool check_collilsion_original(const Eigen::Vector3d& pos,
                                 const Eigen::Vector3d& acc,
                                 const Eigen::Vector3d& car_p);

  // Runtime tuning (used by dynamic_reconfigure).
  // Thread-safe: acquires a mutex and updates internal cached parameters.
  void updatePerceptionParams(const double rhoPerception,
                              const double perception_dmin,
                              const double perception_dmax,
                              const double perception_switch_dist) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    rhoPerception_ = rhoPerception;
    perception_dmin_ = perception_dmin;
    perception_dmax_ = perception_dmax;
    perception_switch_dist_ = perception_switch_dist;
  }

  void setUsePerception(const bool use_perception) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    use_perception_ = use_perception;
  }

  bool getUsePerception() const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    return use_perception_;
  }

  void setUseGaoCollisionModel(const bool use_gao) {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    use_gao_collision_model_ = use_gao;
  }

  bool getUseGaoCollisionModel() const {
    std::lock_guard<std::mutex> lk(tuning_mtx_);
    return use_gao_collision_model_;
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