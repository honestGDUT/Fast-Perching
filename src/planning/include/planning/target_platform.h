#pragma once

#include <eigen3/Eigen/Eigen>
#include <vector>

namespace planning {

class TargetPlatform {
public:
    TargetPlatform();
    ~TargetPlatform() = default;

    void updateTrajectory(const std::vector<double>& t_seq,
                          const std::vector<Eigen::Vector3d>& p_seq,
                          const std::vector<double>& yaw_seq);

    Eigen::Vector3d getPos(double t) const;
    Eigen::Vector3d getVel(double t) const;
    Eigen::Vector3d getAcc(double t) const;
    double getYaw(double t) const;

    Eigen::Vector3d getNormal(double t) const;
    Eigen::Vector3d getTangent(double t) const;
    Eigen::Vector3d getLateral(double t) const;

private:
    std::vector<double> t_seq_;
    std::vector<Eigen::Vector3d> p_seq_;
    std::vector<Eigen::Vector3d> v_seq_;
    std::vector<Eigen::Vector3d> a_seq_;
    std::vector<double> yaw_seq_;
    
    int getIndex(double t) const;
};

} // namespace planning
