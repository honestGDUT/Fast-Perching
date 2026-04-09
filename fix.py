import sys
with open('/home/hzh/catkin_ws/src/Fast-Perching/src/planning/src/planning_nodelet.cpp', 'r') as f:
    c = f.read()

c = c.replace('generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_p, target_v, land_q, 10, traj);',
'''Eigen::Vector3d init_target_a(
      perching_a_amp_x_ * sin(0.0),
      perching_a_amp_y_ * sin(0.0),
      perching_a_amp_z_ * sin(0.0)
    );
    if(targetEstimatorPtr_) { init_target_a.setZero(); }

    generate_new_traj_success = trajOptPtr_->generate_traj(iniState, target_p, target_v, init_target_a, land_q, 10, traj);''')

c = c.replace('trajOptPtr_->generate_traj(iniState, target_p, target_v, land_q, 10, traj, t);',
'trajOptPtr_->generate_traj(iniState, target_p, target_v, fake_target_a, land_q, 10, traj, t);')

with open('/home/hzh/catkin_ws/src/Fast-Perching/src/planning/src/planning_nodelet.cpp', 'w') as f:
    f.write(c)
