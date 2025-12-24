#include <geometry_msgs/PointStamped.h>
#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/Marker.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace {
inline int clampInt(int v, int lo, int hi) {
  return std::max(lo, std::min(hi, v));
}

struct Vec3 {
  double x{0}, y{0}, z{0};
};

}  // namespace

class VirtualCameraNode {
 public:
  VirtualCameraNode() : pnh_("~"), tf_listener_(tf_buffer_) {
    // Topics
    pnh_.param<std::string>("target_odom_topic", target_odom_topic_, std::string("/drone0/planning/target_odom"));

    // Camera frames
    pnh_.param<std::string>("camera_frame", camera_frame_, std::string("camera"));
    pnh_.param<std::string>("world_frame", world_frame_, std::string("world"));

    // Image params (moderate size by default)
    pnh_.param<int>("width", width_, 640);
    pnh_.param<int>("height", height_, 480);
    pnh_.param<double>("fx", fx_, 420.0);
    pnh_.param<double>("fy", fy_, 420.0);
    pnh_.param<double>("cx", cx_, width_ / 2.0);
    pnh_.param<double>("cy", cy_, height_ / 2.0);

    pnh_.param<double>("max_depth", max_depth_, 20.0);
    pnh_.param<int>("rate", rate_hz_, 20);

    // Detection appearance
    pnh_.param<int>("bbox_half_size_px", bbox_half_size_px_, 18);

    // Camera pose mode
    pnh_.param<bool>("publish_camera_tf", publish_camera_tf_, true);

  // Follow UAV/body pose from an odometry topic (recommended for moving camera/FOV).
  // If enabled, the node computes world->camera as: world->body (from odom) * body->camera (extrinsics below).
  pnh_.param<bool>("follow_odom", follow_odom_, true);
  pnh_.param<std::string>("follow_odom_topic", follow_odom_topic_, std::string("/drone0/odom"));
  pnh_.param<bool>("use_odom_orientation", use_odom_orientation_, true);
  pnh_.param<double>("body_to_cam_px", body_to_cam_p_.x, 0.0);
  pnh_.param<double>("body_to_cam_py", body_to_cam_p_.y, 0.0);
  pnh_.param<double>("body_to_cam_pz", body_to_cam_p_.z, 0.0);
  pnh_.param<double>("body_to_cam_qw", body_to_cam_q_wxyz_[0], 1.0);
  pnh_.param<double>("body_to_cam_qx", body_to_cam_q_wxyz_[1], 0.0);
  pnh_.param<double>("body_to_cam_qy", body_to_cam_q_wxyz_[2], 0.0);
  pnh_.param<double>("body_to_cam_qz", body_to_cam_q_wxyz_[3], 0.0);

    pnh_.param<double>("cam_px", cam_p_.x, 0.0);
    pnh_.param<double>("cam_py", cam_p_.y, 0.0);
    pnh_.param<double>("cam_pz", cam_p_.z, 7.0);
    pnh_.param<double>("cam_qw", cam_q_wxyz_[0], 1.0);
    pnh_.param<double>("cam_qx", cam_q_wxyz_[1], 0.0);
    pnh_.param<double>("cam_qy", cam_q_wxyz_[2], 0.0);
    pnh_.param<double>("cam_qz", cam_q_wxyz_[3], 0.0);

  // Camera axis convention for projection.
  // - "x": camera looks along +X (common in robotics body frame)
  // - "z": camera looks along +Z (common in pinhole camera models)
  pnh_.param<std::string>("forward_axis", forward_axis_, std::string("x"));

    // ROS I/O
    target_sub_ = nh_.subscribe(target_odom_topic_, 10, &VirtualCameraNode::targetCb, this, ros::TransportHints().tcpNoDelay());
    if (follow_odom_) {
      follow_odom_sub_ = nh_.subscribe(follow_odom_topic_, 10, &VirtualCameraNode::followOdomCb, this,
                                      ros::TransportHints().tcpNoDelay());
    }
    img_pub_ = pnh_.advertise<sensor_msgs::Image>("image", 1);
    info_pub_ = pnh_.advertise<sensor_msgs::CameraInfo>("camera_info", 1);
    det_pub_ = pnh_.advertise<visualization_msgs::Marker>("detection", 1);
  fov_pub_ = pnh_.advertise<visualization_msgs::Marker>("fov", 1);

    timer_ = nh_.createTimer(ros::Duration(1.0 / std::max(1, rate_hz_)), &VirtualCameraNode::onTimer, this);

    ROS_INFO("virtual_camera_node: target=%s, frames world=%s camera=%s, image=%dx%d", target_odom_topic_.c_str(),
             world_frame_.c_str(), camera_frame_.c_str(), width_, height_);
  }

 private:
  void targetCb(const nav_msgs::Odometry::ConstPtr& msg) {
    last_target_ = *msg;
    have_target_ = true;
  }

  void followOdomCb(const nav_msgs::Odometry::ConstPtr& msg) {
    last_body_odom_ = *msg;
    have_body_odom_ = true;
  }

  void publishCameraTf(ros::Time stamp) {
    if (!publish_camera_tf_) {
      return;
    }

    if (follow_odom_ && have_body_odom_) {
      // Build T_world_body from odom
      tf2::Transform T_w_b;
      const auto& bp = last_body_odom_.pose.pose.position;
      const auto& bq = last_body_odom_.pose.pose.orientation;
      tf2::Quaternion q_w_b(bq.x, bq.y, bq.z, bq.w);
      if (!use_odom_orientation_) {
        q_w_b.setRPY(0.0, 0.0, 0.0);
      }
      T_w_b.setOrigin(tf2::Vector3(bp.x, bp.y, bp.z));
      T_w_b.setRotation(q_w_b);

      // Build T_body_camera from extrinsics
      tf2::Transform T_b_c;
      tf2::Quaternion q_b_c(body_to_cam_q_wxyz_[1], body_to_cam_q_wxyz_[2], body_to_cam_q_wxyz_[3], body_to_cam_q_wxyz_[0]);
      T_b_c.setOrigin(tf2::Vector3(body_to_cam_p_.x, body_to_cam_p_.y, body_to_cam_p_.z));
      T_b_c.setRotation(q_b_c);

      const tf2::Transform T_w_c = T_w_b * T_b_c;

      geometry_msgs::TransformStamped ts;
      ts.header.stamp = stamp;
      ts.header.frame_id = world_frame_;
      ts.child_frame_id = camera_frame_;
      ts.transform.translation.x = T_w_c.getOrigin().x();
      ts.transform.translation.y = T_w_c.getOrigin().y();
      ts.transform.translation.z = T_w_c.getOrigin().z();
      const tf2::Quaternion q = T_w_c.getRotation();
      ts.transform.rotation.x = q.x();
      ts.transform.rotation.y = q.y();
      ts.transform.rotation.z = q.z();
      ts.transform.rotation.w = q.w();
      tf_broadcaster_.sendTransform(ts);
      return;
    }

    geometry_msgs::TransformStamped ts;
    ts.header.stamp = stamp;
    ts.header.frame_id = world_frame_;
    ts.child_frame_id = camera_frame_;
    ts.transform.translation.x = cam_p_.x;
    ts.transform.translation.y = cam_p_.y;
    ts.transform.translation.z = cam_p_.z;
    ts.transform.rotation.w = cam_q_wxyz_[0];
    ts.transform.rotation.x = cam_q_wxyz_[1];
    ts.transform.rotation.y = cam_q_wxyz_[2];
    ts.transform.rotation.z = cam_q_wxyz_[3];

    tf_broadcaster_.sendTransform(ts);
  }

  bool projectWorldPointToPixel(const geometry_msgs::Point& p_w, ros::Time stamp, double& u, double& v, double& z) {
    geometry_msgs::PointStamped pw, pc;
    pw.header.frame_id = world_frame_;
    pw.header.stamp = stamp;
    pw.point = p_w;

    try {
      pc = tf_buffer_.transform(pw, camera_frame_, ros::Duration(0.02));
    } catch (const tf2::TransformException& ex) {
      ROS_WARN_THROTTLE(1.0, "virtual_camera_node: TF transform failed: %s", ex.what());
      return false;
    }

    // Pinhole camera model with configurable forward axis.
    // If forward_axis_ == "x": use +X as optical axis, +Y as left/right, +Z as up/down.
    // If forward_axis_ == "z": use +Z as optical axis (classic computer vision convention).
    double X = 0, Y = 0, Z = 0;
    if (forward_axis_ == "z") {
      X = pc.point.x;
      Y = pc.point.y;
      Z = pc.point.z;
    } else {
      // default: +X forward
      Z = pc.point.x;   // depth
      X = pc.point.y;   // horizontal
      Y = pc.point.z;   // vertical
    }

    if (Z <= 0.05 || Z > max_depth_) {
      return false;
    }

    u = fx_ * (X / Z) + cx_;
    v = fy_ * (Y / Z) + cy_;
    z = Z;
    return true;
  }

  void drawRect(std::vector<uint8_t>& img, int w, int h, int cx, int cy, int half, uint8_t r, uint8_t g, uint8_t b) {
    const int x0 = clampInt(cx - half, 0, w - 1);
    const int x1 = clampInt(cx + half, 0, w - 1);
    const int y0 = clampInt(cy - half, 0, h - 1);
    const int y1 = clampInt(cy + half, 0, h - 1);

    auto setPix = [&](int x, int y) {
      const size_t idx = static_cast<size_t>((y * w + x) * 3);
      img[idx + 0] = r;
      img[idx + 1] = g;
      img[idx + 2] = b;
    };

    for (int x = x0; x <= x1; ++x) {
      setPix(x, y0);
      setPix(x, y1);
    }
    for (int y = y0; y <= y1; ++y) {
      setPix(x0, y);
      setPix(x1, y);
    }
  }

  void publishFovMarker(ros::Time stamp) {
    // Draw a simple wireframe frustum in camera frame.
    // Use intrinsics to compute FOV rays at a fixed depth.
    const double d = 2.0;  // meters
    const double x0 = 0.0;
    const double y0 = 0.0;

    // corners in pixel
    const double u0 = 0.0, v0 = 0.0;
    const double u1 = static_cast<double>(width_ - 1);
    const double v1 = static_cast<double>(height_ - 1);

    auto rayAt = [&](double u, double v) -> geometry_msgs::Point {
      // Convert pixel to normalized ray and scale to depth d.
      const double xn = (u - cx_) / fx_;
      const double yn = (v - cy_) / fy_;

      geometry_msgs::Point p;
      if (forward_axis_ == "z") {
        p.x = xn * d;
        p.y = yn * d;
        p.z = d;
      } else {
        // +X forward
        p.x = d;
        p.y = xn * d;
        p.z = yn * d;
      }
      return p;
    };

    const geometry_msgs::Point c00 = rayAt(u0, v0);
    const geometry_msgs::Point c10 = rayAt(u1, v0);
    const geometry_msgs::Point c11 = rayAt(u1, v1);
    const geometry_msgs::Point c01 = rayAt(u0, v1);

    geometry_msgs::Point origin;
    origin.x = x0;
    origin.y = y0;
    origin.z = 0.0;

    visualization_msgs::Marker mk;
    mk.header.frame_id = camera_frame_;
    mk.header.stamp = stamp;
    mk.ns = "virtual_camera_fov";
    mk.id = 0;
    mk.type = visualization_msgs::Marker::LINE_LIST;
    mk.action = visualization_msgs::Marker::ADD;
    mk.pose.orientation.w = 1.0;
    mk.scale.x = 0.02;
    mk.color.a = 1.0;
    mk.color.r = 0.0;
    mk.color.g = 1.0;
    mk.color.b = 1.0;

    auto addEdge = [&](const geometry_msgs::Point& a, const geometry_msgs::Point& b) {
      mk.points.push_back(a);
      mk.points.push_back(b);
    };

    // origin to corners
    addEdge(origin, c00);
    addEdge(origin, c10);
    addEdge(origin, c11);
    addEdge(origin, c01);
    // outer rectangle
    addEdge(c00, c10);
    addEdge(c10, c11);
    addEdge(c11, c01);
    addEdge(c01, c00);

    fov_pub_.publish(mk);
  }

  void onTimer(const ros::TimerEvent&) {
    const ros::Time stamp = ros::Time::now();

    // Provide camera TF (static-like but timestamped)
    publishCameraTf(stamp);

  // Publish camera frustum
  publishFovMarker(stamp);

    // Build a plain background image
    std::vector<uint8_t> img(static_cast<size_t>(width_ * height_ * 3), 20);

    // Optional grid (light)
    for (int y = 0; y < height_; y += 40) {
      for (int x = 0; x < width_; ++x) {
        const size_t idx = static_cast<size_t>((y * width_ + x) * 3);
        img[idx + 0] = 35;
        img[idx + 1] = 35;
        img[idx + 2] = 35;
      }
    }
    for (int x = 0; x < width_; x += 40) {
      for (int y = 0; y < height_; ++y) {
        const size_t idx = static_cast<size_t>((y * width_ + x) * 3);
        img[idx + 0] = 35;
        img[idx + 1] = 35;
        img[idx + 2] = 35;
      }
    }

    bool detected = false;
    int px = -1, py = -1;
    double depth = 0;

    if (have_target_) {
      geometry_msgs::Point p_w;
      p_w.x = last_target_.pose.pose.position.x;
      p_w.y = last_target_.pose.pose.position.y;
      p_w.z = last_target_.pose.pose.position.z;

      double u = 0, v = 0, z = 0;
      if (projectWorldPointToPixel(p_w, stamp, u, v, z)) {
        px = static_cast<int>(std::round(u));
        py = static_cast<int>(std::round(v));
        depth = z;
        if (px >= 0 && px < width_ && py >= 0 && py < height_) {
          detected = true;
          drawRect(img, width_, height_, px, py, bbox_half_size_px_, 255, 50, 50);
        }
      }
    }

    // Publish Image
    sensor_msgs::Image out;
    out.header.stamp = stamp;
    out.header.frame_id = camera_frame_;
    out.height = height_;
    out.width = width_;
    out.encoding = "rgb8";
    out.is_bigendian = false;
    out.step = width_ * 3;
    out.data = std::move(img);
    img_pub_.publish(out);

    // Publish CameraInfo
    sensor_msgs::CameraInfo info;
    info.header = out.header;
    info.height = height_;
    info.width = width_;
    info.distortion_model = "plumb_bob";
    info.D.assign(5, 0.0);
    info.K = {fx_, 0.0, cx_, 0.0, fy_, cy_, 0.0, 0.0, 1.0};
    info.R = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    info.P = {fx_, 0.0, cx_, 0.0, 0.0, fy_, cy_, 0.0, 0.0, 0.0, 1.0, 0.0};
    info_pub_.publish(info);

    // Publish a simple marker for detection result
    visualization_msgs::Marker mk;
    mk.header.frame_id = camera_frame_;
    mk.header.stamp = stamp;
    mk.ns = "virtual_camera";
    mk.id = 0;
    mk.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
    mk.action = visualization_msgs::Marker::ADD;
    mk.pose.orientation.w = 1.0;
    mk.scale.z = 0.3;
    mk.color.a = 1.0;
    mk.color.r = detected ? 0.2 : 1.0;
    mk.color.g = detected ? 1.0 : 0.2;
    mk.color.b = 0.2;
    mk.pose.position.z = 1.0;

    if (detected) {
      mk.text = "DETECTED target at (u,v)= (" + std::to_string(px) + "," + std::to_string(py) + ") z=" + std::to_string(depth);
    } else {
      mk.text = "NO target";
    }
    det_pub_.publish(mk);
  }

 private:
  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;

  ros::Subscriber target_sub_;
  ros::Subscriber follow_odom_sub_;
  ros::Publisher img_pub_;
  ros::Publisher info_pub_;
  ros::Publisher det_pub_;
  ros::Publisher fov_pub_;

  ros::Timer timer_;

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  tf2_ros::TransformBroadcaster tf_broadcaster_;

  std::string target_odom_topic_;
  std::string camera_frame_;
  std::string world_frame_;
  std::string forward_axis_{"x"};

  int width_{640};
  int height_{480};
  double fx_{420.0}, fy_{420.0}, cx_{320.0}, cy_{240.0};
  double max_depth_{20.0};
  int rate_hz_{20};
  int bbox_half_size_px_{18};

  bool publish_camera_tf_{true};

  bool follow_odom_{true};
  std::string follow_odom_topic_{"/drone0/odom"};
  bool use_odom_orientation_{true};
  Vec3 body_to_cam_p_;
  double body_to_cam_q_wxyz_[4]{1.0, 0.0, 0.0, 0.0};

  Vec3 cam_p_;
  double cam_q_wxyz_[4]{1.0, 0.0, 0.0, 0.0};

  nav_msgs::Odometry last_target_;
  bool have_target_{false};

  nav_msgs::Odometry last_body_odom_;
  bool have_body_odom_{false};
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "virtual_camera_node");
  VirtualCameraNode node;
  ros::spin();
  return 0;
}
