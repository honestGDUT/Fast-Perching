#include <ros/ros.h>

#include <geometry_msgs/PoseStamped.h>
#include <mavros_msgs/PositionTarget.h>
#include <mavros_msgs/SetMode.h>
#include <mavros_msgs/State.h>
#include <mavros_msgs/CommandBool.h>
#include <nav_msgs/Odometry.h>
#include <quadrotor_msgs/PositionCommand.h>

#include <cmath>
#include <string>

class Px4OffboardMission
{
public:
  Px4OffboardMission(ros::NodeHandle& nh, ros::NodeHandle& pnh)
  {
    pnh.param<std::string>("mavros_ns", mavros_ns_, std::string("/iris_0/mavros"));
    pnh.param<std::string>("traj_cmd_topic", traj_cmd_topic_, std::string("/traj_server/position_command"));
    pnh.param<double>("setpoint_rate", setpoint_rate_, 50.0);
    pnh.param<double>("cmd_timeout", cmd_timeout_, 0.2);
    pnh.param<double>("offboard_prestream_time", offboard_prestream_time_, 1.5);
    pnh.param<bool>("auto_arm", auto_arm_, true);
    pnh.param<bool>("auto_offboard", auto_offboard_, true);
    pnh.param<bool>("use_accel_ff", use_accel_ff_, true);
    pnh.param<double>("warn_v_max", warn_v_max_, 6.0);
    pnh.param<double>("warn_a_max", warn_a_max_, 8.0);

    state_sub_ = nh.subscribe<mavros_msgs::State>(
      mavros_ns_ + "/state", 20, &Px4OffboardMission::stateCallback, this, ros::TransportHints().tcpNoDelay());

    odom_sub_ = nh.subscribe<nav_msgs::Odometry>(
      mavros_ns_ + "/local_position/odom", 20, &Px4OffboardMission::odomCallback, this, ros::TransportHints().tcpNoDelay());

    traj_cmd_sub_ = nh.subscribe<quadrotor_msgs::PositionCommand>(
      traj_cmd_topic_, 50, &Px4OffboardMission::trajCmdCallback, this, ros::TransportHints().tcpNoDelay());

    setpoint_pub_ = nh.advertise<mavros_msgs::PositionTarget>(
      mavros_ns_ + "/setpoint_raw/local", 50);

    arm_client_ = nh.serviceClient<mavros_msgs::CommandBool>(mavros_ns_ + "/cmd/arming");
    mode_client_ = nh.serviceClient<mavros_msgs::SetMode>(mavros_ns_ + "/set_mode");

    mission_start_time_ = ros::Time::now();

    ROS_INFO("[offboard_mission] mavros_ns=%s", mavros_ns_.c_str());
    ROS_INFO("[offboard_mission] traj_cmd_topic=%s", traj_cmd_topic_.c_str());
    ROS_INFO("[offboard_mission] setpoint_rate=%.1fHz, cmd_timeout=%.3fs, prestream=%.2fs",
             setpoint_rate_, cmd_timeout_, offboard_prestream_time_);
  }

  void spin()
  {
    ros::Rate rate(setpoint_rate_);

    while (ros::ok())
    {
      ros::spinOnce();

      mavros_msgs::PositionTarget sp = buildSetpoint();
      setpoint_pub_.publish(sp);

      runMissionFSM();

      rate.sleep();
    }
  }

private:
  enum class MissionState
  {
    WAIT_ODOM = 0,
    PRESTREAM,
    REQUEST_OFFBOARD,
    REQUEST_ARM,
    TRACKING
  };

  ros::Subscriber state_sub_;
  ros::Subscriber odom_sub_;
  ros::Subscriber traj_cmd_sub_;
  ros::Publisher setpoint_pub_;

  ros::ServiceClient arm_client_;
  ros::ServiceClient mode_client_;

  mavros_msgs::State mav_state_;
  nav_msgs::Odometry odom_;
  quadrotor_msgs::PositionCommand traj_cmd_;

  bool has_state_ = false;
  bool has_odom_ = false;
  bool has_cmd_ = false;

  bool hover_pose_set_ = false;
  geometry_msgs::Pose hover_pose_;

  ros::Time last_cmd_time_;
  ros::Time mission_start_time_;
  ros::Time prestream_start_time_;
  ros::Time last_mode_req_time_;
  ros::Time last_arm_req_time_;

  MissionState mission_state_ = MissionState::WAIT_ODOM;

  std::string mavros_ns_;
  std::string traj_cmd_topic_;
  double setpoint_rate_ = 50.0;
  double cmd_timeout_ = 0.2;
  double offboard_prestream_time_ = 1.5;
  bool auto_arm_ = true;
  bool auto_offboard_ = true;
  bool use_accel_ff_ = true;

  double warn_v_max_ = 6.0;
  double warn_a_max_ = 8.0;

  void stateCallback(const mavros_msgs::State::ConstPtr& msg)
  {
    mav_state_ = *msg;
    has_state_ = true;
  }

  void odomCallback(const nav_msgs::Odometry::ConstPtr& msg)
  {
    odom_ = *msg;
    has_odom_ = true;
  }

  void trajCmdCallback(const quadrotor_msgs::PositionCommand::ConstPtr& msg)
  {
    traj_cmd_ = *msg;
    has_cmd_ = true;
    last_cmd_time_ = ros::Time::now();

    const double vx = traj_cmd_.velocity.x;
    const double vy = traj_cmd_.velocity.y;
    const double vz = traj_cmd_.velocity.z;
    const double speed = std::sqrt(vx * vx + vy * vy + vz * vz);

    const double ax = traj_cmd_.acceleration.x;
    const double ay = traj_cmd_.acceleration.y;
    const double az = traj_cmd_.acceleration.z;
    const double acc = std::sqrt(ax * ax + ay * ay + az * az);

    if (speed > warn_v_max_)
    {
      ROS_WARN_THROTTLE(1.0, "[offboard_mission] traj speed high: %.2f m/s", speed);
    }
    if (acc > warn_a_max_)
    {
      ROS_WARN_THROTTLE(1.0, "[offboard_mission] traj acc high: %.2f m/s^2", acc);
    }
  }

  mavros_msgs::PositionTarget buildSetpoint()
  {
    mavros_msgs::PositionTarget sp;
    sp.header.stamp = ros::Time::now();
    sp.coordinate_frame = mavros_msgs::PositionTarget::FRAME_LOCAL_NED;

    // use all pos/vel/yaw by default, optionally enable accel feedforward.
    sp.type_mask = 0;

    if (!use_accel_ff_)
    {
      sp.type_mask |= mavros_msgs::PositionTarget::IGNORE_AFX |
                      mavros_msgs::PositionTarget::IGNORE_AFY |
                      mavros_msgs::PositionTarget::IGNORE_AFZ;
    }

    // We do not provide yaw rate.
    sp.type_mask |= mavros_msgs::PositionTarget::IGNORE_YAW_RATE;

    if (has_cmd_ && !isCmdTimeout())
    {
      hover_pose_set_ = false;

      sp.position.x = traj_cmd_.position.x;
      sp.position.y = traj_cmd_.position.y;
      sp.position.z = traj_cmd_.position.z;

      sp.velocity.x = traj_cmd_.velocity.x;
      sp.velocity.y = traj_cmd_.velocity.y;
      sp.velocity.z = traj_cmd_.velocity.z;

      sp.acceleration_or_force.x = traj_cmd_.acceleration.x;
      sp.acceleration_or_force.y = traj_cmd_.acceleration.y;
      sp.acceleration_or_force.z = traj_cmd_.acceleration.z;

      sp.yaw = traj_cmd_.yaw;
      // sp.yaw_rate = traj_cmd_.yaw_dot;
      
      // Update hover_pose_ with the latest command so that if the command disconnects,
      // it hovers exactly where the trajectory left off!
      hover_pose_.position = traj_cmd_.position;
      // create quaternion from hover yaw to lock it
      hover_pose_.orientation.w = cos(sp.yaw / 2.0);
      hover_pose_.orientation.x = 0;
      hover_pose_.orientation.y = 0;
      hover_pose_.orientation.z = sin(sp.yaw / 2.0);
    }
    else if (has_odom_)
    {
      if (!hover_pose_set_)
      {
        hover_pose_ = odom_.pose.pose;
        if (!has_cmd_)
        {
          hover_pose_.position.z = 3.0; // 还没有收到轨迹时，自动起飞到3.0米高度悬停
        }
        hover_pose_set_ = true;
      }

      // fail-safe hover when command is stale.
      sp.position.x = hover_pose_.position.x;
      sp.position.y = hover_pose_.position.y;
      sp.position.z = hover_pose_.position.z;

      sp.velocity.x = 0.0;
      sp.velocity.y = 0.0;
      sp.velocity.z = 0.0;

      sp.acceleration_or_force.x = 0.0;
      sp.acceleration_or_force.y = 0.0;
      sp.acceleration_or_force.z = 0.0;

      sp.yaw = getYawFromQuat(hover_pose_.orientation.x,
                              hover_pose_.orientation.y,
                              hover_pose_.orientation.z,
                              hover_pose_.orientation.w);
                              
      if (has_cmd_) {
        ROS_WARN_THROTTLE(1.0, "[offboard_mission] trajectory command timeout, hold current pose.");
      } else {
        ROS_INFO_THROTTLE(2.0, "[offboard_mission] waiting for trajectory, auto-takeoff to 1.0m.");
      }
    }
    else
    {
      // startup fallback
      sp.position.x = 0.0;
      sp.position.y = 0.0;
      sp.position.z = 1.0;
      sp.velocity.x = 0.0;
      sp.velocity.y = 0.0;
      sp.velocity.z = 0.0;
      sp.acceleration_or_force.x = 0.0;
      sp.acceleration_or_force.y = 0.0;
      sp.acceleration_or_force.z = 0.0;
      sp.yaw = 0.0;
    }

    return sp;
  }

  void runMissionFSM()
  {
    const ros::Time now = ros::Time::now();

    switch (mission_state_)
    {
      case MissionState::WAIT_ODOM:
      {
        if (has_odom_ && has_state_)
        {
          prestream_start_time_ = now;
          mission_state_ = MissionState::PRESTREAM;
          ROS_INFO("[offboard_mission] WAIT_ODOM -> PRESTREAM");
        }
        break;
      }

      case MissionState::PRESTREAM:
      {
        if ((now - prestream_start_time_).toSec() >= offboard_prestream_time_)
        {
          mission_state_ = MissionState::REQUEST_OFFBOARD;
          ROS_INFO("[offboard_mission] PRESTREAM done -> REQUEST_OFFBOARD");
        }
        break;
      }

      case MissionState::REQUEST_OFFBOARD:
      {
        if (!auto_offboard_)
        {
          mission_state_ = MissionState::REQUEST_ARM;
          break;
        }

        if (mav_state_.mode == "OFFBOARD")
        {
          mission_state_ = MissionState::REQUEST_ARM;
          ROS_INFO("[offboard_mission] OFFBOARD already enabled -> REQUEST_ARM");
          break;
        }

        if ((now - last_mode_req_time_).toSec() > 1.0)
        {
          mavros_msgs::SetMode mode_cmd;
          mode_cmd.request.custom_mode = "OFFBOARD";
          if (mode_client_.call(mode_cmd) && mode_cmd.response.mode_sent)
          {
            ROS_INFO("[offboard_mission] OFFBOARD request sent.");
          }
          else
          {
            ROS_WARN("[offboard_mission] OFFBOARD request failed.");
          }
          last_mode_req_time_ = now;
        }
        break;
      }

      case MissionState::REQUEST_ARM:
      {
        if (!auto_arm_)
        {
          mission_state_ = MissionState::TRACKING;
          ROS_INFO("[offboard_mission] auto_arm=false -> TRACKING");
          break;
        }

        if (mav_state_.armed)
        {
          mission_state_ = MissionState::TRACKING;
          ROS_INFO("[offboard_mission] Vehicle armed -> TRACKING");
          break;
        }

        if ((now - last_arm_req_time_).toSec() > 1.0)
        {
          mavros_msgs::CommandBool arm_cmd;
          arm_cmd.request.value = true;
          if (arm_client_.call(arm_cmd) && arm_cmd.response.success)
          {
            ROS_INFO("[offboard_mission] ARM request sent.");
          }
          else
          {
            ROS_WARN("[offboard_mission] ARM request failed.");
          }
          last_arm_req_time_ = now;
        }
        break;
      }

      case MissionState::TRACKING:
      {
        ROS_INFO_THROTTLE(2.0,
          "[offboard_mission] TRACKING | mode=%s armed=%d cmd_age=%.3fs",
          mav_state_.mode.c_str(), mav_state_.armed,
          has_cmd_ ? (now - last_cmd_time_).toSec() : -1.0);
        break;
      }
    }
  }

  bool isCmdTimeout() const
  {
    if (!has_cmd_) return true;
    return (ros::Time::now() - last_cmd_time_).toSec() > cmd_timeout_;
  }

  static double getYawFromQuat(double x, double y, double z, double w)
  {
    return std::atan2(2.0 * (x * y + w * z),
                      w * w + x * x - y * y - z * z);
  }
};

int main(int argc, char** argv)
{
  ros::init(argc, argv, "px4_offboard_mission_node");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");

  Px4OffboardMission node(nh, pnh);
  node.spin();

  return 0;
}
