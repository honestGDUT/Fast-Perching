#include "planning/target_platform.h"
#include <cmath>
#include <algorithm>
#include <iostream>

namespace planning {

TargetPlatform::TargetPlatform() {}

void TargetPlatform::updateTrajectory(const std::vector<double>& t_seq,
                                      const std::vector<Eigen::Vector3d>& p_seq,
                                      const std::vector<double>& yaw_seq) {
    t_seq_ = t_seq;
    p_seq_ = p_seq;
    yaw_seq_ = yaw_seq;
    
    int n = t_seq.size();
    v_seq_.resize(n);
    a_seq_.resize(n);
    
    for (int i = 0; i < n; ++i) {
        if (i == 0) {
            v_seq_[i] = (p_seq[1] - p_seq[0]) / (t_seq[1] - t_seq[0]);
        } else if (i == n - 1) {
            v_seq_[i] = (p_seq[n-1] - p_seq[n-2]) / (t_seq[n-1] - t_seq[n-2]);
        } else {
            v_seq_[i] = (p_seq[i+1] - p_seq[i-1]) / (t_seq[i+1] - t_seq[i-1]);
        }
    }
    
    for (int i = 0; i < n; ++i) {
        if (i == 0) {
            a_seq_[i] = (v_seq_[1] - v_seq_[0]) / (t_seq[1] - t_seq[0]);
        } else if (i == n - 1) {
            a_seq_[i] = (v_seq_[n-1] - v_seq_[n-2]) / (t_seq[n-1] - t_seq[n-2]);
        } else {
            a_seq_[i] = (v_seq_[i+1] - v_seq_[i-1]) / (t_seq[i+1] - t_seq[i-1]);
        }
    }
}

int TargetPlatform::getIndex(double t) const {
    if (t_seq_.empty()) return -1;
    if (t <= t_seq_.front()) return 0;
    if (t >= t_seq_.back()) return t_seq_.size() - 2;
    
    auto it = std::lower_bound(t_seq_.begin(), t_seq_.end(), t);
    int idx = std::distance(t_seq_.begin(), it) - 1;
    return std::max(0, std::min((int)t_seq_.size() - 2, idx));
}

Eigen::Vector3d TargetPlatform::getPos(double t) const {
    if (t_seq_.empty()) return Eigen::Vector3d::Zero();
    if (t >= t_seq_.back()) {
        double dt = t - t_seq_.back();
        return p_seq_.back() + v_seq_.back() * dt;
    }
    if (t <= t_seq_.front()) return p_seq_.front();

    int idx = getIndex(t);
    double dt = t_seq_[idx+1] - t_seq_[idx];
    if (dt < 1e-6) return p_seq_[idx];
    double alpha = (t - t_seq_[idx]) / dt;
    return p_seq_[idx] * (1.0 - alpha) + p_seq_[idx+1] * alpha;
}

Eigen::Vector3d TargetPlatform::getVel(double t) const {
    if (t_seq_.empty()) return Eigen::Vector3d::Zero();
    if (t >= t_seq_.back()) return v_seq_.back();
    if (t <= t_seq_.front()) return v_seq_.front();

    int idx = getIndex(t);
    double dt = t_seq_[idx+1] - t_seq_[idx];
    if (dt < 1e-6) return v_seq_[idx];
    double alpha = (t - t_seq_[idx]) / dt;
    return v_seq_[idx] * (1.0 - alpha) + v_seq_[idx+1] * alpha;
}

Eigen::Vector3d TargetPlatform::getAcc(double t) const {
    if (t_seq_.empty()) return Eigen::Vector3d::Zero();
    if (t >= t_seq_.back()) return Eigen::Vector3d::Zero();
    if (t <= t_seq_.front()) return a_seq_.front();

    int idx = getIndex(t);
    double dt = t_seq_[idx+1] - t_seq_[idx];
    if (dt < 1e-6) return a_seq_[idx];
    double alpha = (t - t_seq_[idx]) / dt;
    return a_seq_[idx] * (1.0 - alpha) + a_seq_[idx+1] * alpha;
}

double TargetPlatform::getYaw(double t) const {
    if (t_seq_.empty()) return 0.0;
    if (t >= t_seq_.back()) return yaw_seq_.back();
    if (t <= t_seq_.front()) return yaw_seq_.front();

    int idx = getIndex(t);
    double dt = t_seq_[idx+1] - t_seq_[idx];
    if (dt < 1e-6) return yaw_seq_[idx];
    double alpha = (t - t_seq_[idx]) / dt;
    return yaw_seq_[idx] * (1.0 - alpha) + yaw_seq_[idx+1] * alpha;
}

Eigen::Vector3d TargetPlatform::getNormal(double t) const {
    return Eigen::Vector3d(0, 0, 1);
}

Eigen::Vector3d TargetPlatform::getTangent(double t) const {
    double yaw = getYaw(t);
    return Eigen::Vector3d(std::cos(yaw), std::sin(yaw), 0).normalized();
}

Eigen::Vector3d TargetPlatform::getLateral(double t) const {
    Eigen::Vector3d tangent = getTangent(t);
    Eigen::Vector3d normal = getNormal(t);
    return normal.cross(tangent).normalized();
}

} // namespace planning
