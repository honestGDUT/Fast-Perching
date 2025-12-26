#include <geometry_msgs/PointStamped.h>
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include <std_msgs/Bool.h>
#include <visualization_msgs/Marker.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

struct DetectionResult {
  bool in_fov{false};
  Eigen::Vector2d uv_norm{Eigen::Vector2d::Zero()};
  double depth{0.0};
};

static Eigen::Quaterniond quatFromMsg(const geometry_msgs::Quaternion& q) {
  return Eigen::Quaterniond(q.w, q.x, q.y, q.z);
}

static DetectionResult detectInPinholeFov(const Eigen::Vector3d& p_cam,
                                         double fx, double fy, double cx, double cy,
                                         int width, int height) {
  DetectionResult r;
  r.depth = p_cam.x();
  if (p_cam.x() <= 1e-6) {
    r.in_fov = false;
    return r;
  }

  // camera frame: x forward, y left, z up (consistent with existing FOV viz in odom_visualization)
  const double u = fx * (p_cam.y() / p_cam.x()) + cx;
  const double v = fy * (p_cam.z() / p_cam.x()) + cy;

  r.uv_norm.x() = (u - cx) / fx;
  r.uv_norm.y() = (v - cy) / fy;

  r.in_fov = (u >= 0.0 && u < static_cast<double>(width) && v >= 0.0 && v < static_cast<double>(height));
  return r;
}

int main(int argc, char** argv) {
  ros::init(argc, argv, "down_fov_detector");
  ros::NodeHandle nh("~");

  std::string drone_odom_topic{ "/drone0/odom" };
  std::string target_odom_topic{ "/target/odom" };
  std::string out_prefix{ "down_fov" };

  nh.param("drone_odom_topic", drone_odom_topic, drone_odom_topic);
  nh.param("target_odom_topic", target_odom_topic, target_odom_topic);
  nh.param("out_prefix", out_prefix, out_prefix);

  // Pinhole intrinsics
  // Default intrinsics are chosen to match the RViz FOV visualization in `odom_visualization`:
  //   |uv_norm.x| <= 0.82, |uv_norm.y| <= 0.64
  // where uv_norm = ((u-cx)/fx, (v-cy)/fy) = (y_cam/x_cam, z_cam/x_cam).
  // With cx=width/2, cy=height/2, the image boundary mapping is:
  //   fx = (width/2)  / 0.82
  //   fy = (height/2) / 0.64
  int width = 640, height = 480;
  double fx = 390.2439024390244, fy = 375.0, cx = 320.0, cy = 240.0;
  nh.param("width", width, width);
  nh.param("height", height, height);
  nh.param("fx", fx, fx);
  nh.param("fy", fy, fy);
  nh.param("cx", cx, cx);
  nh.param("cy", cy, cy);

  // Extrinsic: body -> down camera rotation (R_bc). Default is "down-looking".
  // Convention used here: body frame same as odom_visualization FOV (x forward, y left, z up).
  // Down camera frame: x forward (optical axis), y left, z up.
  // To look down, we rotate body so that camera x aligns with body -z.
  double rpy_roll = 0.0, rpy_pitch = 1.57079632679, rpy_yaw = 0.0;
  nh.param("R_bc_roll", rpy_roll, rpy_roll);
  nh.param("R_bc_pitch", rpy_pitch, rpy_pitch);
  nh.param("R_bc_yaw", rpy_yaw, rpy_yaw);

  Eigen::AngleAxisd Rx(rpy_roll, Eigen::Vector3d::UnitX());
  Eigen::AngleAxisd Ry(rpy_pitch, Eigen::Vector3d::UnitY());
  Eigen::AngleAxisd Rz(rpy_yaw, Eigen::Vector3d::UnitZ());
  Eigen::Quaterniond q_bc = (Rz * Ry * Rx);

  // Optional translation body->camera
  double t_bc_x = 0.0, t_bc_y = 0.0, t_bc_z = 0.0;
  nh.param("t_bc_x", t_bc_x, t_bc_x);
  nh.param("t_bc_y", t_bc_y, t_bc_y);
  nh.param("t_bc_z", t_bc_z, t_bc_z);
  Eigen::Vector3d t_bc(t_bc_x, t_bc_y, t_bc_z);

  ros::Publisher in_fov_pub = nh.advertise<std_msgs::Bool>(out_prefix + std::string("/in_fov"), 10);
  ros::Publisher uv_pub = nh.advertise<geometry_msgs::PointStamped>(out_prefix + std::string("/uv_norm"), 10);
  ros::Publisher marker_pub = nh.advertise<visualization_msgs::Marker>(out_prefix + std::string("/ray_marker"), 10);

  nav_msgs::Odometry::ConstPtr last_drone_odom;
  nav_msgs::Odometry::ConstPtr last_target_odom;

  auto try_publish = [&]() {
    if (!last_drone_odom || !last_target_odom) return;

    const auto& od = *last_drone_odom;
    const auto& ot = *last_target_odom;

    Eigen::Vector3d p_wb(od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z);
    Eigen::Quaterniond q_wb = quatFromMsg(od.pose.pose.orientation);

    Eigen::Vector3d p_wt(ot.pose.pose.position.x, ot.pose.pose.position.y, ot.pose.pose.position.z);

    // world -> body
    Eigen::Vector3d p_b = q_wb.inverse() * (p_wt - p_wb);

    // body -> camera
    Eigen::Vector3d p_c = q_bc.inverse() * (p_b - t_bc);

    DetectionResult r = detectInPinholeFov(p_c, fx, fy, cx, cy, width, height);

    std_msgs::Bool in;
    in.data = r.in_fov;
    in_fov_pub.publish(in);

    geometry_msgs::PointStamped uv;
    uv.header.stamp = ros::Time::now();
    uv.header.frame_id = "camera";
    uv.point.x = r.uv_norm.x();
    uv.point.y = r.uv_norm.y();
    uv.point.z = r.depth;
    uv_pub.publish(uv);

    // Debug marker: ray from camera origin to target point in world
    visualization_msgs::Marker m;
    m.header.frame_id = od.header.frame_id;
    m.header.stamp = ros::Time::now();
    m.ns = "down_fov_ray";
    m.id = 0;
    m.type = visualization_msgs::Marker::LINE_LIST;
    m.action = visualization_msgs::Marker::ADD;
    m.scale.x = 0.03;
    m.color.a = 1.0;
    m.color.r = r.in_fov ? 0.0 : 1.0;
    m.color.g = r.in_fov ? 1.0 : 0.0;
    m.color.b = 0.0;

    geometry_msgs::Point p0, p1;
    p0.x = p_wb.x();
    p0.y = p_wb.y();
    p0.z = p_wb.z();
    p1.x = p_wt.x();
    p1.y = p_wt.y();
    p1.z = p_wt.z();
    m.points.push_back(p0);
    m.points.push_back(p1);
    marker_pub.publish(m);
  };

  ros::Subscriber drone_sub = nh.subscribe<nav_msgs::Odometry>(
      drone_odom_topic, 10,
      [&](const nav_msgs::Odometry::ConstPtr& msg) {
        last_drone_odom = msg;
        try_publish();
      });

  ros::Subscriber target_sub = nh.subscribe<nav_msgs::Odometry>(
      target_odom_topic, 10,
      [&](const nav_msgs::Odometry::ConstPtr& msg) {
        last_target_odom = msg;
        try_publish();
      });

  ROS_INFO_STREAM("down_fov_detector started. drone_odom_topic=" << drone_odom_topic
                                                             << " target_odom_topic=" << target_odom_topic);

  ros::spin();
  return 0;
}
