#include <eigen3/Eigen/Dense>
#include <ros/ros.h>
#include <ros/console.h>
#include <ros/ros.h>
#include <ros/console.h>
#include <tf/tf.h>
#include <tf/transform_datatypes.h>
#include <nav_msgs/Odometry.h>
#include <mavros_msgs/CommandLong.h>
#include <mavros_msgs/CommandBool.h> 
#include <quadrotor_msgs/PolynomialTrajectory.h>
#include <quadrotor_msgs/PositionCommand.h>
#include <geometry_msgs/PoseStamped.h>
#include <sensor_msgs/PointCloud2.h>
#include <math.h>
#include <nav_msgs/Path.h>
#include <iostream>
#include <ros/ros.h>
#include <vector>
using namespace std;
#define PI acos(-1)
#define HOVER_SEG_NUM 1000
#define hover_yaw PI/2
const int  _DIM_x = 0;
const int  _DIM_y = 1;
const int  _DIM_z = 2;

int hover_init_flag = 0;
int hover_stop_flag = 0;
double destination_yaw = 0;
double last_detect_time = 0;
bool emegency_flag = false;
vector<Eigen::Vector3d> history_poslist;

Eigen::Vector4d target_detected_pos;

int vis_id = 0;
using namespace std;
int emer_cur = 0;
int _poly_order_min, _poly_order_max;
int ec = 0;

double yaw_controller(double yaw, double odom_yaw){


    double k = 1;
    double error;
    if(fabs(odom_yaw-yaw)<=PI){
        error = yaw-odom_yaw;
    }
    else if(yaw-odom_yaw<-PI){
        error=yaw-odom_yaw+2*PI;
    }
    else{
        error = yaw-odom_yaw-2*PI;
    }
    double c_yaw;
    //cout<<"k*error : "<<k*error<<endl;

    //proportional control
    double ampl_threshold = 0.15;
    if(k*error > ampl_threshold)
        c_yaw = ampl_threshold;
    else if(k*error < (-1 * ampl_threshold))
        c_yaw = -1 * ampl_threshold;
    else
        c_yaw = k*error;

    //1-level control
    // double time_taw = 0.05;
    // if(error < 0.2){
    //     c_yaw = error * (1 - exp(-1 * yaw_pass_time / time_taw));      
    // }
    return c_yaw+odom_yaw;
    //return k*error+odom_yaw;
} 

class TrajectoryServer
{
private:

    // Subscribers
    ros::Subscriber _odom_sub;
    ros::Subscriber _traj_sub;
    ros::Subscriber _predict_sub;

    // publishers
    ros::Publisher _cmd_pub;
    // visualization publishers removed

    ros::ServiceClient command_client; // 用来发送长指令
    ros::ServiceClient arming_client;
    bool disarm_triggered = false;

    // configuration for trajectory
    int _n_segment = 0;
    int _traj_id = 0;
    uint32_t _traj_flag = 0;
    Eigen::VectorXd _time;
    Eigen::Vector3d final_pos;
    vector<Eigen::MatrixXd>_normalizedcoeflist;
    vector<int> _order;

    double _vis_traj_width = 0.2;
    double mag_coeff;
    ros::Time _final_time = ros::TIME_MIN;
    ros::Time _start_time = ros::TIME_MAX;
    double _start_yaw = 0.0, _final_yaw = 0.0;
    // state of the server
    //enum ServerState{INIT, TRAJ, HOVER} state = INIT;
    enum ServerState{INIT = 0, TRAJ, HOVER, LAND} state = INIT;;
    nav_msgs::Odometry _odom;
    quadrotor_msgs::PositionCommand _cmd;
    // visualization message holders removed


    sensor_msgs::PointCloud2 traj_pts;
public:
    
    vector<Eigen::VectorXd> CList;   // Position coefficients vector, used to record all the pre-compute 'n choose k' combinatorial for the bernstein coefficients .
    vector<Eigen::VectorXd> CvList; // Velocity coefficients vector.
    vector<Eigen::VectorXd> CaList; // Acceleration coefficients vector.

    TrajectoryServer(ros::NodeHandle & handle)
    {   
        _odom_sub = 
            handle.subscribe("/iris_0/mavros/local_position/odom", 50, &TrajectoryServer::rcvOdometryCallback, this, ros::TransportHints().tcpNoDelay());

        arming_client = handle.serviceClient<mavros_msgs::CommandBool>("/iris_0/mavros/cmd/arming");

        // 注意检查服务名，通常是 cmd/command
        command_client = handle.serviceClient<mavros_msgs::CommandLong>("/iris_0/mavros/cmd/command");

        _traj_sub =
            handle.subscribe("/drone0/trajectory", 2, &TrajectoryServer::rcvTrajectoryCallabck, this);

        _predict_sub  = 
            handle.subscribe( "front_pos_forpredict", 1, &TrajectoryServer::frontPosPredictCallback, this);

        _cmd_pub = 
            handle.advertise<quadrotor_msgs::PositionCommand>("position_command", 50);

        // visualization publishers removed
        
        double pos_gain[3] = {5.7, 5.7, 6.2};
        double vel_gain[3] = {3.4, 3.4, 4.0};
        setGains(pos_gain, vel_gain);

        // _vis_traj.header.stamp       = ros::Time::now();
        // _vis_traj.header.frame_id    = "world";
        // _vis_traj.ns = "trajectory/trajectory";
        // _vis_traj.id = vis_id;
        // _vis_traj.type = visualization_msgs::Marker::SPHERE_LIST;
        // _vis_traj.action = visualization_msgs::Marker::ADD;
        // _vis_traj.scale.x = _vis_traj_width/1.3;
        // _vis_traj.scale.y = _vis_traj_width/1.3;
        // _vis_traj.scale.z = _vis_traj_width/1.3;
        // _vis_traj.pose.orientation.x = 0.0;
        // _vis_traj.pose.orientation.y = 0.0;
        // _vis_traj.pose.orientation.z = 0.0;
        // _vis_traj.pose.orientation.w = 1.0;
        // _vis_traj.color.r = 1.0;
        // _vis_traj.color.g = 1.0;
        // _vis_traj.color.b = 0.0;
        // _vis_traj.color.a = 0.0;
        // _vis_traj.points.clear();

        // _vis_pos.header.stamp       = ros::Time::now();
        // _vis_pos.header.frame_id    = "world";
        // _vis_pos.ns = "/desired_pos";
        // _vis_pos.id = 0;
        // _vis_pos.type = visualization_msgs::Marker::SPHERE_LIST;
        // _vis_pos.action = visualization_msgs::Marker::ADD;
        // _vis_pos.scale.x = _vis_traj_width;
        // _vis_pos.scale.y = _vis_traj_width;
        // _vis_pos.scale.z = _vis_traj_width;
        // _vis_pos.pose.orientation.x = 0.0;
        // _vis_pos.pose.orientation.y = 0.0;
        // _vis_pos.pose.orientation.z = 0.0;
        // _vis_pos.pose.orientation.w = 1.0;
        // _vis_pos.color.r = 1.0;
        // _vis_pos.color.g = 0.0;
        // _vis_pos.color.b = 1.0;
        // _vis_pos.color.a = 1.0;
        // _vis_pos.points.clear();

    }

    void setGains(double pos_gain[3], double vel_gain[3])
    {
        _cmd.kx[_DIM_x] = pos_gain[_DIM_x];
        _cmd.kx[_DIM_y] = pos_gain[_DIM_y];
        _cmd.kx[_DIM_z] = pos_gain[_DIM_z];

        _cmd.kv[_DIM_x] = vel_gain[_DIM_x];
        _cmd.kv[_DIM_y] = vel_gain[_DIM_y];
        _cmd.kv[_DIM_z] = vel_gain[_DIM_z];
    }

    bool cmd_flag = false;
    void frontPosPredictCallback(const nav_msgs::Path & front_pos){
        target_detected_pos << front_pos.poses[0].pose.position.x, front_pos.poses[0].pose.position.y, front_pos.poses[0].pose.position.z, front_pos.poses[0].pose.orientation.x;
    }
    void rcvOdometryCallback(const nav_msgs::Odometry & odom)
    {
        // ROS_WARN("state = %d",state);

        // if (odom.child_frame_id == "X" || odom.child_frame_id == "O") return ;
        // #1. store the odometry
        _odom = odom;
    // visualization removed (_vis_cmd)

        if(state == INIT )
        {
            //ROS_WARN("[TRAJ SERVER] Pub initial pos command");
            _cmd.position   = _odom.pose.pose.position;
            // _cmd.position.x = 0.0;
            // _cmd.position.y = 0.0;
            // _cmd.position.z = 3.0;
            
            _cmd.header.stamp = _odom.header.stamp;
            _cmd.header.frame_id = "/world";
            //_cmd.trajectory_flag = _traj_flag;
            _cmd.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;

            _cmd.velocity.x = 0.0;
            _cmd.velocity.y = 0.0;
            _cmd.velocity.z = 0.0;
            
            _cmd.acceleration.x = 0.0;
            _cmd.acceleration.y = 0.0;
            _cmd.acceleration.z = 0.0;

            _cmd.jerk.x = 0.0;
            _cmd.jerk.y = 0.0;
            _cmd.jerk.z = 0.0;
            _cmd.yaw = hover_yaw;
            _cmd_pub.publish(_cmd);
            state = HOVER;
            // ROS_WARN("[TRAJ SERVER] Published initial pos command.");
            // visualization removed
            return;
        }


        // change the order between #2 and #3. zxzxzxzx
        
        // #2. try to calculate the new state
        // 判定条件：
        // 1. odom.header.stamp - _start_time : 当前实际时间距离轨迹开始经过了多久
        // 2. / mag_coeff : 用于如果做了时间缩放(时间膨胀/收缩系数)
        // 3. > (_final_time - _start_time) : 如果实际上跑的时间超过了这条轨迹规定的总时长，就认为跑完了
        if (state == TRAJ && ( (odom.header.stamp - _start_time).toSec() / mag_coeff >= (_final_time - _start_time).toSec() ) )
        {
            state = LAND;
            hover_init_flag = 1;
            ROS_WARN("[TRAJ SERVER] Trajectory completed.");
            _traj_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_COMPLETED;
        }

        // #3. try to publish command
        pubPositionCommand();
    }

    void rcvTrajectoryCallabck(const quadrotor_msgs::PolynomialTrajectory & traj)
    {
        //ROS_WARN("[SERVER] Recevied The Trajectory with %.3lf.", _start_time.toSec());
        //ROS_WARN("[SERVER] Now the odom time is : ");
        // #1. try to execuse the action
        
        if (traj.action == quadrotor_msgs::PolynomialTrajectory::ACTION_ADD)
        {   
            // ROS_WARN("[SERVER] Adding a new trajectory with ID %d.", traj.trajectory_id);
            if(emegency_flag){
                emegency_flag = false;
                history_poslist.clear();
                emer_cur = -1;
            }
            state        = TRAJ;
            _traj_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
            _traj_id = traj.trajectory_id;
            _n_segment = traj.num_segment;
            _final_time = _start_time = traj.header.stamp;
            _time.resize(_n_segment);

            _order.clear();
            _normalizedcoeflist.clear();
            for (int idx = 0; idx < _n_segment; ++idx)
            {
                _final_time += ros::Duration(traj.time[idx]);
                _time(idx) = traj.time[idx];
                _order.push_back(traj.order[idx]);
            }

            _start_yaw = traj.start_yaw;
            _final_yaw = traj.final_yaw;
            mag_coeff  = traj.mag_coeff;

            
           
            
            //ROS_WARN("stack the coefficients");
            int shift = 0;
            for (size_t idx = 0; idx < traj.num_segment; idx++)
            {     
                int order = traj.order[idx];
                Eigen::MatrixXd coefmat;
                coefmat = Eigen::MatrixXd::Zero(3,order+1);


                for (int j = 0; j <= order; j++)
                {
                    coefmat(0, j) = traj.coef_x[shift + j];
                    coefmat(1, j) = traj.coef_y[shift + j];
                    coefmat(2, j) = traj.coef_z[shift + j];
                }
                _normalizedcoeflist.push_back(coefmat);
                shift += (order + 1);
            }
            hover_stop_flag = 0;
        }
        else if (traj.action == quadrotor_msgs::PolynomialTrajectory::ACTION_ABORT) 
        {
            ROS_WARN("[SERVER] Aborting the trajectory.");
            state = HOVER;
            hover_init_flag = 1;
            _traj_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_COMPLETED;
        }
        else if (traj.action == quadrotor_msgs::PolynomialTrajectory::ACTION_WARN_IMPOSSIBLE)
        {
            state = HOVER;
            hover_init_flag = 1;
            hover_stop_flag = 0;
            _traj_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_IMPOSSIBLE;
        }
        else if(traj.action==quadrotor_msgs::PositionCommand::ACTION_STOP){
            ROS_WARN("Emergency!!!");
            state = HOVER;
            hover_init_flag = 1;
            emegency_flag = true;
            _traj_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_COMPLETED;
        }
    }

    void pubPositionCommand()
    {
        // #1. check if it is right state
        if (state == INIT) return;
        if (state == HOVER)
        {
            if (hover_init_flag == 1){
                _cmd.position = _odom.pose.pose.position;
                hover_init_flag = 0;
            }
        
            // _cmd.position   = _odom.pose.pose.position;
            // _cmd.position.x = _odom.pose.pose.position.x;
            // _cmd.position.y = _odom.pose.pose.position.y;
            // _cmd.position.z = _odom.pose.pose.position.z;
            // ROS_INFO_ONCE("Hovering at position x: %.3f, y: %.3f, z: %.3f", _cmd.position.x, _cmd.position.y, _cmd.position.z);
            if(!emegency_flag){
                Eigen::Vector3d cur_pos;
                cur_pos<<_cmd.position.x,_cmd.position.y,_cmd.position.z;
                history_poslist.push_back(cur_pos);
                emer_cur++;
            }
            // _cmd.yaw = atan2(_odom.pose.pose.orientation.y, _odom.pose.pose.orientation.x);
           // _cmd.yaw = _odom.pose.pose.orientation.;
            // _cmd.yaw =hover_yaw;
            //hzc
                
            _cmd.header.stamp = _odom.header.stamp;
            _cmd.header.frame_id = "/world";
            _cmd.trajectory_flag = _traj_flag;
            if(emegency_flag){
                if(ec==0){
                    emer_cur -= 1;
                    ec++;
                }
                else{
                    ec--;
                }
                if (emer_cur < 0) emer_cur = 0;
                _cmd.position.x = history_poslist[emer_cur][0];
                _cmd.position.y = history_poslist[emer_cur][1];
                _cmd.position.z = history_poslist[emer_cur][2];
            }
            _cmd.velocity.x = 0.0;
            _cmd.velocity.y = 0.0;
            _cmd.velocity.z = 0.0;
            
            _cmd.acceleration.x = 0.0;
            _cmd.acceleration.y = 0.0;
            _cmd.acceleration.z = 0.0;

            _cmd.jerk.x = 0.0;
            _cmd.jerk.y = 0.0;
            _cmd.jerk.z = 0.0;
            _cmd.yaw = atan2(_cmd.velocity.y, _cmd.velocity.x);
            // _cmd.yaw = hover_yaw;
        }
        // #2. locate the trajectory segment
        if (state == TRAJ)
        {
            _cmd.header.stamp = _odom.header.stamp;

            _cmd.header.frame_id = "/world";
            _cmd.trajectory_flag = _traj_flag;
            _cmd.trajectory_id = _traj_id;

            double t = max(0.0, (_odom.header.stamp - _start_time).toSec());// / mag_coeff;;
        // #3. calculate the desired states
            int seg_idx;
            double dur;
            for (seg_idx = 0;
             seg_idx < _n_segment &&
             t > (dur = _time[seg_idx]);
             seg_idx++)
            {
                t -= dur;
            }
            if (seg_idx == _n_segment)
            {
                seg_idx--;
                t += _time[seg_idx];
            }
            t /= _time[seg_idx];


            const int cur_order = _order[seg_idx];
            const int cur_poly_num = cur_order + 1;
            Eigen::Vector3d pos(0.0, 0.0, 0.0);
            Eigen::Vector3d vel(0.0, 0.0, 0.0);
            Eigen::Vector3d acc(0.0, 0.0, 0.0);
            Eigen::Vector3d jerk(0.0,0.0,0.0);

            double tn = 1.0,tnvel=1.0,tnacc=1.0,tnjerk = 1.0;
            int n=1,k=1,l=2,j_1=1,j_2=2,j_3=3;
            for (int i = cur_order; i >= 0; i--)
            {
                pos += tn * _normalizedcoeflist[seg_idx].col(i);
                tn *= t;
                if(i<=cur_order-1){
                    vel+=n*tnvel*_normalizedcoeflist[seg_idx].col(i);
                    tnvel*=t;
                    n++;
                    if(i<=cur_order-2){
                        acc+=l*k*tnacc*_normalizedcoeflist[seg_idx].col(i);
                        tnacc*=t;
                        l++;
                        k++;
                        if(i<=cur_order-3){
                            jerk+=j_1*j_2*j_3*tnjerk*_normalizedcoeflist[seg_idx].col(i);
                            tnjerk*=t;
                            j_1++;
                            j_2++;
                            j_3++;
                        }
                    }
                }
            }
            vel/=_time[seg_idx];
            acc/=(_time[seg_idx]*_time[seg_idx]);
            jerk/=(_time[seg_idx]*_time[seg_idx]*_time[seg_idx]);

            _cmd.position.x = pos[0];
            _cmd.position.y = pos[1];
            _cmd.position.z = pos[2];
            _cmd.velocity.x = vel[0];
            _cmd.velocity.y = vel[1];
            _cmd.velocity.z = vel[2];
            _cmd.acceleration.x = acc[0];
            _cmd.acceleration.y = acc[1];
            _cmd.acceleration.z = acc[2];   

            _cmd.jerk.x = jerk[0];
            _cmd.jerk.y = jerk[1];
            _cmd.jerk.z = jerk[2]; 
            _cmd.yaw = atan2(_cmd.velocity.y, _cmd.velocity.x);
            //  _cmd.yaw = hover_yaw;
            _cmd.yaw_dot = 0.01;
        }

        if (state == LAND){
                if (!disarm_triggered) {
                // 使用 CommandLong 进行强制加锁
                mavros_msgs::CommandLong disarm_cmd;
                disarm_cmd.request.broadcast = false;
                disarm_cmd.request.command = 400; // MAV_CMD_COMPONENT_ARM_DISARM
                disarm_cmd.request.param1 = 0.0;  // 0: Disarm, 1: Arm
                disarm_cmd.request.param2 = 21196.0; // 21196: 强制操作的 Magic Number (Force)

                if (command_client.call(disarm_cmd) && disarm_cmd.response.success) {
                    ROS_WARN("[TRAJ SERVER] FORCE DISARM sent successfully!");
                    disarm_triggered = true;
                } else {
                    ROS_ERROR_THROTTLE(1.0, "[TRAJ SERVER] Failed to FORCE Disarm! Result: %d", disarm_cmd.response.result);
                }
            }
            ROS_INFO_ONCE("current_position x: %.3f, y: %.3f, z: %.3f", _odom.pose.pose.position.x, _odom.pose.pose.position.y, _odom.pose.pose.position.z);
            // 保持 _cmd.position 为轨迹末尾的期望位置，而不是跟随无人机当前位置
            // 否则在落地的瞬间或者产生延迟时，命令位置会发生跳变和剧震
            _cmd.velocity.x = 0.0;
            _cmd.velocity.y = 0.0;
            _cmd.velocity.z = 0.0;
            
            _cmd.acceleration.x = 0.0;
            _cmd.acceleration.y = 0.0;
            _cmd.acceleration.z = 0.0;

            _cmd.jerk.x = 0.0;
            _cmd.jerk.y = 0.0;
            _cmd.jerk.z = 0.0;
            _cmd.yaw = hover_yaw;
        }
        // #4. just publish

        _cmd_pub.publish(_cmd);

    }
};


int main(int argc, char **argv)
{
  ros::init(argc, argv, "traj_server");
  // ros::NodeHandle node;
  ros::NodeHandle nh("~");

  TrajectoryServer server(nh);

  ros::spin();

  return 0;
}