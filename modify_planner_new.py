import re

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/planning/src/planning_nodelet.cpp", "r") as f:
    text = f.read()

text = text.replace(
'''    generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_p, target_v, land_q, 10, traj);''', 
'''    traj_opt::TargetStateFunc target_state_func = [this, target_p, target_v, land_q](double t_pred, Eigen::Vector3d& tp, Eigen::Vector3d& tv, Eigen::Vector3d& ta, double& tyaw) {
        AckermannState ack_state;
        if (this->targetEstimatorPtr_ && this->targetEstimatorPtr_->getAckermannState(ack_state)) {
            tp = this->target_platform_->getPos(t_pred);
            tv = this->target_platform_->getVel(t_pred);
            ta = this->target_platform_->getAcc(t_pred);
            tyaw = this->target_platform_->getYaw(t_pred);
        } else {
            tp = target_p + target_v * t_pred;
            tv = target_v;
            ta.setZero();
            tyaw = 0.0;
        }
    };
    generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_state_func, perching_axis_, perching_theta_, 10, traj);'''
)

text = text.replace(
'''        trajOptPtr_->generate_traj(iniState, target_p, target_v, land_q, 10, traj, t);''',
'''        traj_opt::TargetStateFunc target_state_func_replan = [this, target_p, target_v, land_q](double t_pred, Eigen::Vector3d& tp, Eigen::Vector3d& tv, Eigen::Vector3d& ta, double& tyaw) {
            AckermannState ack_state;
            if (this->targetEstimatorPtr_ && this->targetEstimatorPtr_->getAckermannState(ack_state)) {
                tp = this->target_platform_->getPos(t_pred);
                tv = this->target_platform_->getVel(t_pred);
                ta = this->target_platform_->getAcc(t_pred);
                tyaw = this->target_platform_->getYaw(t_pred);
            } else {
                tp = target_p + target_v * t_pred;
                tv = target_v;
                ta.setZero();
                tyaw = 0.0;
            }
        };
        trajOptPtr_->generate_traj(iniState, target_state_func_replan, perching_axis_, perching_theta_, 10, traj, t);'''
)

with open("/home/hzh/catkin_ws/src/Fast-Perching/src/planning/src/planning_nodelet.cpp", "w") as f:
    f.write(text)

