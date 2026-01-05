#include "planning/target_estimator.h"
#include <iostream>

namespace planning {

TargetEstimator::TargetEstimator() {
  x_.setZero();
  P_.setIdentity();
  P_ *= 1.0; // Initial uncertainty

  Q_.setIdentity();
  Q_.diagonal() << 0.01, 0.01, 0.01, 0.01, 0.1, 0.1, 0.1; // Process noise

  R_.setIdentity();
  R_.diagonal() << 0.1, 0.1, 0.1, 0.1; // Measurement noise
}

void TargetEstimator::init(const Eigen::Vector3d& pos, double theta) {
  x_.head<3>() = pos;
  x_(3) = theta;
  x_.tail<3>().setZero();
  initialized_ = true;
  last_update_time_ = ros::Time::now();
}

TargetEstimator::StateVec TargetEstimator::predictState(double dt) const {
  StateVec next_x = x_;
  double v_h = x_(4);
  double v_v = x_(5);
  double theta = x_(3);
  double omega = x_(6);

  if (std::abs(omega) > 0.001) {
    next_x(0) += (v_h / omega) * (sin(theta + omega * dt) - sin(theta));
    next_x(1) += (v_h / omega) * (-cos(theta + omega * dt) + cos(theta));
    next_x(3) += omega * dt;
  } else {
    next_x(0) += v_h * cos(theta) * dt;
    next_x(1) += v_h * sin(theta) * dt;
    next_x(3) += omega * dt;
  }
  next_x(2) += v_v * dt;
  
  // Normalize theta
  while (next_x(3) > M_PI) next_x(3) -= 2.0 * M_PI;
  while (next_x(3) < -M_PI) next_x(3) += 2.0 * M_PI;

  return next_x;
}

void TargetEstimator::predict(double dt) {
  if (!initialized_) return;

  // Jacobian F
  StateMat F = StateMat::Identity();
  double v_h = x_(4);
  double theta = x_(3);
  double omega = x_(6);

  if (std::abs(omega) > 0.001) {
    double sin_t = sin(theta);
    double cos_t = cos(theta);
    double sin_tw = sin(theta + omega * dt);
    double cos_tw = cos(theta + omega * dt);

    F(0, 3) = (v_h / omega) * (cos_tw - cos_t);
    F(0, 4) = (1.0 / omega) * (sin_tw - sin_t);
    F(0, 6) = (dt * v_h / omega) * cos_tw - (v_h / (omega * omega)) * (sin_tw - sin_t);

    F(1, 3) = (v_h / omega) * (sin_tw - sin_t);
    F(1, 4) = (1.0 / omega) * (-cos_tw + cos_t);
    F(1, 6) = (dt * v_h / omega) * sin_tw - (v_h / (omega * omega)) * (-cos_tw + cos_t);
    
    F(3, 6) = dt;
  } else {
    double sin_t = sin(theta);
    double cos_t = cos(theta);
    
    F(0, 3) = -v_h * sin_t * dt;
    F(0, 4) = cos_t * dt;
    
    F(1, 3) = v_h * cos_t * dt;
    F(1, 4) = sin_t * dt;
    
    F(3, 6) = dt;
  }
  F(2, 5) = dt;

  // Predict state
  x_ = predictState(dt);

  // Predict covariance
  P_ = F * P_ * F.transpose() + Q_;
}

void TargetEstimator::update(const Eigen::Vector3d& pos, double theta) {
  if (!initialized_) {
    init(pos, theta);
    return;
  }

  Eigen::Vector4d z;
  z << pos, theta;

  // Measurement matrix H (we measure x, y, z, theta)
  Eigen::Matrix<double, 4, 7> H;
  H.setZero();
  H(0, 0) = 1;
  H(1, 1) = 1;
  H(2, 2) = 1;
  H(3, 3) = 1;

  // Innovation
  Eigen::Vector4d y = z - H * x_;
  // Normalize theta innovation
  while (y(3) > M_PI) y(3) -= 2.0 * M_PI;
  while (y(3) < -M_PI) y(3) += 2.0 * M_PI;

  Eigen::Matrix<double, 4, 4> S = H * P_ * H.transpose() + R_;
  Eigen::Matrix<double, 7, 4> K = P_ * H.transpose() * S.inverse();

  x_ = x_ + K * y;
  P_ = (StateMat::Identity() - K * H) * P_;
  
  // Normalize theta
  while (x_(3) > M_PI) x_(3) -= 2.0 * M_PI;
  while (x_(3) < -M_PI) x_(3) += 2.0 * M_PI;
}

} // namespace planning
