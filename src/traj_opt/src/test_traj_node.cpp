/**
 * @file test_traj_node.cpp
 * @brief 测试轨迹生成节点：生成圆形、正方形或爱心轨迹，发布 PositionCommand 给 px4ctrl
 * 
 * 使用方法:
 *   rosrun traj_opt test_traj_node _shape:=circle _radius:=1.5 _height:=2.0 _period:=8.0 _speed:=0.8
 *   rosrun traj_opt test_traj_node _shape:=square _side:=2.0  _height:=2.0 _period:=16.0 _speed:=0.5
 *   rosrun traj_opt test_traj_node _shape:=heart  _heart_size:=1.0 _height:=2.0 _period:=25.0
 * 
 * 触发方式: 
 *   rostopic pub /test_traj/start std_msgs/Empty "{}" --once     # 开始
 *   rostopic pub /test_traj/stop  std_msgs/Empty "{}" --once     # 停止并悬停
 */

#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/PoseStamped.h>
#include <visualization_msgs/Marker.h>
#include <quadrotor_msgs/PositionCommand.h>
#include <std_msgs/Empty.h>
#include <std_msgs/String.h>
#include <std_msgs/Float32.h>
#include <eigen3/Eigen/Dense>
#include <cmath>
#include <string>
#include <vector>

class TestTrajectory
{
public:
    TestTrajectory(ros::NodeHandle& nh)
    {
        // ========== 参数加载 ==========
        nh.param<std::string>("shape", shape_, "circle");   // "circle", "square", or "heart"
        nh.param("radius", radius_, 1.5);                   // 圆半径 (m)
        nh.param("side", side_, 2.0);                       // 正方形边长 (m)
        nh.param("height", height_, 2.0);                   // 飞行高度 (m)
        nh.param("period", period_, 8.0);                   // 一圈/一周的时间 (s)
        nh.param("speed", speed_, 0.8);                     // 正方形匀速飞行速度 (m/s)
        nh.param("center_x", center_x_, 0.0);              // 轨迹中心 X
        nh.param("center_y", center_y_, 0.0);              // 轨迹中心 Y
        nh.param("yaw", yaw_, M_PI / 2.0);                 // 固定偏航角
        nh.param("heart_size", heart_size_, 1.0);           // 爱心大小缩放因子 (m)

        // ========== 订阅与发布 ==========
        odom_sub_ = nh.subscribe("/iris_0/mavros/local_position/odom", 50,
                                 &TestTrajectory::odomCallback, this,
                                 ros::TransportHints().tcpNoDelay());

        start_sub_ = nh.subscribe("/test_traj/start", 1, &TestTrajectory::startCallback, this);
        stop_sub_  = nh.subscribe("/test_traj/stop",  1, &TestTrajectory::stopCallback, this);
        shape_sub_ = nh.subscribe("/test_traj/shape", 1, &TestTrajectory::shapeCallback, this);

        cmd_pub_ = nh.advertise<quadrotor_msgs::PositionCommand>("/traj_server/position_command", 50);

        // RViz 可视化发布器
        des_path_pub_  = nh.advertise<nav_msgs::Path>("/test_traj/desired_path", 10);
        real_path_pub_ = nh.advertise<nav_msgs::Path>("/test_traj/real_path", 10);
        error_pub_     = nh.advertise<std_msgs::Float32>("/test_traj/tracking_error", 50);
        des_marker_pub_  = nh.advertise<visualization_msgs::Marker>("/test_traj/desired_pos_marker", 10);
        real_marker_pub_ = nh.advertise<visualization_msgs::Marker>("/test_traj/real_pos_marker", 10);

        // 初始化 Path 消息
        des_path_.header.frame_id  = "world";
        real_path_.header.frame_id = "world";

        // 100Hz 定时器
        timer_ = nh.createTimer(ros::Duration(0.01), &TestTrajectory::timerCallback, this);

        // 设定 PID 增益（发送给 px4ctrl 的 kx/kv）
        double pos_gain[3] = {5.7, 5.7, 6.2};
        double vel_gain[3] = {3.4, 3.4, 4.0};
        for (int i = 0; i < 3; i++) {
            cmd_.kx[i] = pos_gain[i];
            cmd_.kv[i] = vel_gain[i];
        }

        // 正方形轨迹：根据 speed 重新计算 period
        if (shape_ == "square") {
            period_ = 4.0 * side_ / speed_;
        }
        // 圆形轨迹：根据 period 计算角速度
        omega_ = 2.0 * M_PI / period_;

        // 爱心轨迹：预计算弧长参数化查找表
        if (shape_ == "heart") {
            precomputeHeartArcLength();
        }

        ROS_INFO("[TestTraj] Shape: %s", shape_.c_str());
        if (shape_ == "circle") {
            ROS_INFO("[TestTraj] Radius=%.2f, Period=%.2f, Omega=%.4f", radius_, period_, omega_);
        } else if (shape_ == "square") {
            ROS_INFO("[TestTraj] Side=%.2f, Speed=%.2f, Period=%.2f", side_, speed_, period_);
        } else if (shape_ == "heart") {
            ROS_INFO("[TestTraj] HeartSize=%.2f, Period=%.2f", heart_size_, period_);
        }
        ROS_INFO("[TestTraj] Center=(%.2f, %.2f), Height=%.2f", center_x_, center_y_, height_);
        ROS_INFO("[TestTraj] Publish: rostopic pub /test_traj/start std_msgs/Empty \"{}\" --once");
    }

private:
    // ===================== 回调函数 =====================

    void odomCallback(const nav_msgs::OdometryConstPtr& msg)
    {
        odom_ = *msg;
        has_odom_ = true;
    }

    void startCallback(const std_msgs::EmptyConstPtr& /*msg*/)
    {
        if (!has_odom_) {
            ROS_ERROR("[TestTraj] No odom received yet! Cannot start.");
            return;
        }
        running_ = true;
        start_time_ = ros::Time::now();
        // 使用当前位置作为中心（如果未手动设定）
        if (center_x_ == 0.0 && center_y_ == 0.0) {
            center_x_ = odom_.pose.pose.position.x;
            center_y_ = odom_.pose.pose.position.y;
        }
        // 以当前飞行高度作为轨迹高度
        height_ = odom_.pose.pose.position.z;
        // 清空历史轨迹
        des_path_.poses.clear();
        real_path_.poses.clear();
        ROS_INFO("[TestTraj] ===== START: %s trajectory, height=%.2f =====", shape_.c_str(), height_);
    }

    void stopCallback(const std_msgs::EmptyConstPtr& /*msg*/)
    {
        running_ = false;
        ROS_INFO("[TestTraj] ===== STOP: hovering =====");
    }

    void shapeCallback(const std_msgs::StringConstPtr& msg)
    {
        if (msg->data == "circle" || msg->data == "square" || msg->data == "heart") {
            shape_ = msg->data;
            if (shape_ == "square") {
                period_ = 4.0 * side_ / speed_;
            }
            omega_ = 2.0 * M_PI / period_;
            if (shape_ == "heart") {
                precomputeHeartArcLength();
            }
            ROS_INFO("[TestTraj] Shape changed to: %s", shape_.c_str());
        } else {
            ROS_WARN("[TestTraj] Unknown shape: %s. Use 'circle', 'square', or 'heart'.", msg->data.c_str());
        }
    }

    void timerCallback(const ros::TimerEvent& /*event*/)
    {
        if (!has_odom_) return;

        cmd_.header.stamp = ros::Time::now();
        cmd_.header.frame_id = "world";
        cmd_.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;

        if (!running_) {
            // 悬停：保持当前位置
            if (!hover_set_) {
                hover_pos_ << odom_.pose.pose.position.x,
                              odom_.pose.pose.position.y,
                              odom_.pose.pose.position.z;
                hover_set_ = true;
            }
            cmd_.position.x = hover_pos_.x();
            cmd_.position.y = hover_pos_.y();
            cmd_.position.z = hover_pos_.z();
            cmd_.velocity.x = cmd_.velocity.y = cmd_.velocity.z = 0;
            cmd_.acceleration.x = cmd_.acceleration.y = cmd_.acceleration.z = 0;
            cmd_.jerk.x = cmd_.jerk.y = cmd_.jerk.z = 0;
            cmd_.yaw = yaw_;
            cmd_pub_.publish(cmd_);
            return;
        }

        hover_set_ = false;
        double t = (ros::Time::now() - start_time_).toSec();

        if (shape_ == "circle") {
            generateCircle(t);
        } else if (shape_ == "square") {
            generateSquare(t);
        } else if (shape_ == "heart") {
            generateHeart(t);
        }

        cmd_.yaw = yaw_;
        cmd_pub_.publish(cmd_);

        // ========== RViz 可视化 ==========
        ros::Time now = ros::Time::now();

        // 1. 期望轨迹路径点
        geometry_msgs::PoseStamped des_pose;
        des_pose.header.stamp = now;
        des_pose.header.frame_id = "world";
        des_pose.pose.position = cmd_.position;
        des_pose.pose.orientation.w = 1.0;
        des_path_.header.stamp = now;
        des_path_.poses.push_back(des_pose);
        // 限制长度，防止内存溢出
        if (des_path_.poses.size() > 10000) des_path_.poses.erase(des_path_.poses.begin());
        des_path_pub_.publish(des_path_);

        // 2. 实际飞行轨迹路径点
        geometry_msgs::PoseStamped real_pose;
        real_pose.header.stamp = now;
        real_pose.header.frame_id = "world";
        real_pose.pose = odom_.pose.pose;
        real_path_.header.stamp = now;
        real_path_.poses.push_back(real_pose);
        if (real_path_.poses.size() > 10000) real_path_.poses.erase(real_path_.poses.begin());
        real_path_pub_.publish(real_path_);

        // 3. 发布跟踪误差
        double ex = cmd_.position.x - odom_.pose.pose.position.x;
        double ey = cmd_.position.y - odom_.pose.pose.position.y;
        double ez = cmd_.position.z - odom_.pose.pose.position.z;
        double error = sqrt(ex*ex + ey*ey + ez*ez);
        std_msgs::Float32 err_msg;
        err_msg.data = error;
        error_pub_.publish(err_msg);

        // 4. 期望位置 Marker（绿色球）
        {
            visualization_msgs::Marker m;
            m.header.frame_id = "world";
            m.header.stamp = now;
            m.ns = "desired";
            m.id = 0;
            m.type = visualization_msgs::Marker::SPHERE;
            m.action = visualization_msgs::Marker::ADD;
            m.pose.position = cmd_.position;
            m.pose.orientation.w = 1.0;
            m.scale.x = m.scale.y = m.scale.z = 0.15;
            m.color.r = 0.0; m.color.g = 1.0; m.color.b = 0.0; m.color.a = 1.0;
            des_marker_pub_.publish(m);
        }

        // 5. 实际位置 Marker（红色球）
        {
            visualization_msgs::Marker m;
            m.header.frame_id = "world";
            m.header.stamp = now;
            m.ns = "real";
            m.id = 1;
            m.type = visualization_msgs::Marker::SPHERE;
            m.action = visualization_msgs::Marker::ADD;
            m.pose = odom_.pose.pose;
            m.scale.x = m.scale.y = m.scale.z = 0.15;
            m.color.r = 1.0; m.color.g = 0.0; m.color.b = 0.0; m.color.a = 1.0;
            real_marker_pub_.publish(m);
        }

        ROS_INFO_THROTTLE(2.0, "[TestTraj] Error: %.4f m", error);
    }

    // ===================== 圆形轨迹 =====================
    // p(t) = center + R * [cos(ωt), sin(ωt), 0]
    // v(t) = R * ω * [-sin(ωt), cos(ωt), 0]
    // a(t) = R * ω² * [-cos(ωt), -sin(ωt), 0]  （向心加速度）
    // j(t) = R * ω³ * [sin(ωt), -cos(ωt), 0]

    void generateCircle(double t)
    {
        double theta = omega_ * t;
        double ct = cos(theta);
        double st = sin(theta);

        // 位置
        cmd_.position.x = center_x_ + radius_ * ct;
        cmd_.position.y = center_y_ + radius_ * st;
        cmd_.position.z = height_;

        // 速度
        cmd_.velocity.x = -radius_ * omega_ * st;
        cmd_.velocity.y =  radius_ * omega_ * ct;
        cmd_.velocity.z = 0;

        // 加速度（向心）
        cmd_.acceleration.x = -radius_ * omega_ * omega_ * ct;
        cmd_.acceleration.y = -radius_ * omega_ * omega_ * st;
        cmd_.acceleration.z = 0;

        // 加加速度
        cmd_.jerk.x =  radius_ * omega_ * omega_ * omega_ * st;
        cmd_.jerk.y = -radius_ * omega_ * omega_ * omega_ * ct;
        cmd_.jerk.z = 0;

        ROS_INFO_THROTTLE(2.0, "[TestTraj] Circle: t=%.1f pos=(%.2f,%.2f,%.2f) vel=(%.2f,%.2f)",
            t, cmd_.position.x, cmd_.position.y, cmd_.position.z,
            cmd_.velocity.x, cmd_.velocity.y);
    }

    // ===================== 正方形轨迹 =====================
    //
    //   3 ←←←← 2          正方形四条边
    //   ↓      ↑           从角0出发逆时针走
    //   ↓      ↑           每条边飞行时间 = side / speed
    //   0 →→→→ 1
    //
    // 角点坐标（以 center 为中心）:
    //   0: (-s/2, -s/2)   1: (+s/2, -s/2)
    //   2: (+s/2, +s/2)   3: (-s/2, +s/2)
    //
    // 在每条边上做匀速运动，提供精确的 p, v, a=0, j=0

    void generateSquare(double t)
    {
        double half = side_ / 2.0;
        double edge_time = side_ / speed_;

        // 循环时间
        double t_mod = fmod(t, period_);
        if (t_mod < 0) t_mod += period_;

        int edge = (int)(t_mod / edge_time);
        if (edge > 3) edge = 3;
        double t_edge = t_mod - edge * edge_time;
        double frac = t_edge / edge_time; // 0~1 该边上的进度

        // 四个角点
        Eigen::Vector2d corners[4];
        corners[0] << center_x_ - half, center_y_ - half;
        corners[1] << center_x_ + half, center_y_ - half;
        corners[2] << center_x_ + half, center_y_ + half;
        corners[3] << center_x_ - half, center_y_ + half;

        Eigen::Vector2d p0 = corners[edge];
        Eigen::Vector2d p1 = corners[(edge + 1) % 4];
        Eigen::Vector2d dir = (p1 - p0).normalized();

        // 匀速运动
        Eigen::Vector2d pos = p0 + dir * speed_ * t_edge;
        Eigen::Vector2d vel = dir * speed_;

        cmd_.position.x = pos.x();
        cmd_.position.y = pos.y();
        cmd_.position.z = height_;

        cmd_.velocity.x = vel.x();
        cmd_.velocity.y = vel.y();
        cmd_.velocity.z = 0;

        // 匀速 → 加速度和jerk为0
        cmd_.acceleration.x = 0;
        cmd_.acceleration.y = 0;
        cmd_.acceleration.z = 0;

        cmd_.jerk.x = 0;
        cmd_.jerk.y = 0;
        cmd_.jerk.z = 0;

        ROS_INFO_THROTTLE(2.0, "[TestTraj] Square: edge=%d frac=%.2f pos=(%.2f,%.2f,%.2f) vel=(%.2f,%.2f)",
            edge, frac, cmd_.position.x, cmd_.position.y, cmd_.position.z,
            cmd_.velocity.x, cmd_.velocity.y);
    }

    // ===================== 爱心轨迹 =====================
    //
    // 基础心形参数方程 (θ ∈ [0, 2π])，全程 C∞ 连续:
    //   x_raw(θ) = 16 sin³(θ)
    //   y_raw(θ) = 13 cos(θ) - 5 cos(2θ) - 2 cos(3θ) - cos(4θ)
    //
    // 缩放到实际尺寸: heart_size_ 控制，使心形宽度约为 2*heart_size_ 米
    //   scale = heart_size_ / 16.0
    //   x(θ) = scale * x_raw(θ)
    //   y(θ) = scale * y_raw(θ)
    //
    // 为了实现匀速飞行（避免在尖端处极慢、在弧顶处极快），
    // 预计算弧长参数化查找表，将均匀的弧长 s 映射回 θ。
    //
    // 解析导数（对 θ）:
    //   dx/dθ = 16 * 3 sin²(θ) cos(θ) = 48 sin²(θ) cos(θ)
    //   dy/dθ = -13 sin(θ) + 10 sin(2θ) + 6 sin(3θ) + 4 sin(4θ)
    //
    //   d²x/dθ² = 48 [2 sin(θ) cos²(θ) - sin³(θ)]
    //            = 48 sin(θ) [2 cos²(θ) - sin²(θ)]
    //            = 48 sin(θ) [3 cos²(θ) - 1]
    //   d²y/dθ² = -13 cos(θ) + 20 cos(2θ) + 18 cos(3θ) + 16 cos(4θ)

    /// 心形曲线 x_raw, y_raw 及其对 θ 的一二阶导数
    void heartRaw(double theta,
                  double &x, double &y,
                  double &dx, double &dy,
                  double &ddx, double &ddy) const
    {
        double st  = sin(theta);
        double ct  = cos(theta);
        double s2t = sin(2.0 * theta);
        double c2t = cos(2.0 * theta);
        double s3t = sin(3.0 * theta);
        double c3t = cos(3.0 * theta);
        double s4t = sin(4.0 * theta);
        double c4t = cos(4.0 * theta);

        // 位置
        x = 16.0 * st * st * st;
        y = 13.0 * ct - 5.0 * c2t - 2.0 * c3t - c4t;

        // 一阶导数 dx/dθ, dy/dθ
        dx = 48.0 * st * st * ct;
        dy = -13.0 * st + 10.0 * s2t + 6.0 * s3t + 4.0 * s4t;

        // 二阶导数 d²x/dθ², d²y/dθ²
        ddx = 48.0 * st * (3.0 * ct * ct - 1.0);
        ddy = -13.0 * ct + 20.0 * c2t + 18.0 * c3t + 16.0 * c4t;
    }

    /// 预计算弧长参数化查找表 (arclen_table_)
    /// arclen_table_[i] = 从 θ=0 到 θ=i*dθ 的累计弧长
    void precomputeHeartArcLength()
    {
        const int N = HEART_TABLE_SIZE_;
        double dtheta = 2.0 * M_PI / N;
        double scale = heart_size_ / 16.0;

        arclen_table_.resize(N + 1);
        arclen_table_[0] = 0.0;

        for (int i = 1; i <= N; i++)
        {
            double theta = i * dtheta;
            double x, y, dx, dy, ddx, ddy;
            heartRaw(theta, x, y, dx, dy, ddx, ddy);

            double ds = scale * sqrt(dx * dx + dy * dy) * dtheta;
            arclen_table_[i] = arclen_table_[i - 1] + ds;
        }

        heart_total_arclen_ = arclen_table_[N];
        ROS_INFO("[TestTraj] Heart total arc length: %.3f m, period: %.1f s, avg speed: %.3f m/s",
                 heart_total_arclen_, period_, heart_total_arclen_ / period_);
    }

    /// 通过弧长 s 反查 θ (二分搜索)
    double arcLenToTheta(double s) const
    {
        const int N = HEART_TABLE_SIZE_;
        double dtheta = 2.0 * M_PI / N;

        // 将 s 映射到 [0, total_arclen)
        s = fmod(s, heart_total_arclen_);
        if (s < 0) s += heart_total_arclen_;

        // 二分查找
        int lo = 0, hi = N;
        while (lo < hi - 1)
        {
            int mid = (lo + hi) / 2;
            if (arclen_table_[mid] <= s)
                lo = mid;
            else
                hi = mid;
        }

        // 线性插值
        double s_lo = arclen_table_[lo];
        double s_hi = arclen_table_[hi];
        double frac = (s_hi > s_lo) ? (s - s_lo) / (s_hi - s_lo) : 0.0;
        double theta = (lo + frac) * dtheta;

        return theta;
    }

    void generateHeart(double t)
    {
        double scale = heart_size_ / 16.0;

        // 匀速弧长参数化: s(t) = (total_arclen / period) * t
        double avg_speed = heart_total_arclen_ / period_;
        double s = avg_speed * t;
        double theta = arcLenToTheta(s);

        // 获取位置和导数
        double xr, yr, dxr, dyr, ddxr, ddyr;
        heartRaw(theta, xr, yr, dxr, dyr, ddxr, ddyr);

        // ds/dθ (弧长对θ的微分)
        double ds_dtheta = scale * sqrt(dxr * dxr + dyr * dyr);
        // 避免除零 (θ=0 时心形底部尖端)
        if (ds_dtheta < 1e-6) ds_dtheta = 1e-6;

        // dθ/dt = (ds/dt) / (ds/dθ) = avg_speed / ds_dtheta
        double dtheta_dt = avg_speed / ds_dtheta;

        // 位置 (注意: 心形 y_raw 是竖直方向，映射到 XY 平面)
        // 心形 x_raw → 飞机 x 轴，心形 y_raw → 飞机 y 轴
        cmd_.position.x = center_x_ + scale * xr;
        cmd_.position.y = center_y_ + scale * yr;
        cmd_.position.z = height_;

        // 速度: dp/dt = dp/dθ * dθ/dt
        double vx = scale * dxr * dtheta_dt;
        double vy = scale * dyr * dtheta_dt;
        cmd_.velocity.x = vx;
        cmd_.velocity.y = vy;
        cmd_.velocity.z = 0;

        // d(ds/dθ)/dθ = scale * (dxr*ddxr + dyr*ddyr) / sqrt(dxr² + dyr²)
        double speed_raw = sqrt(dxr * dxr + dyr * dyr);
        double dspeed_dtheta = (speed_raw > 1e-6) ?
            scale * (dxr * ddxr + dyr * ddyr) / speed_raw : 0.0;

        // d²θ/dt² = - (dθ/dt)² * dspeed_dtheta / ds_dtheta
        double d2theta_dt2 = -dtheta_dt * dtheta_dt * dspeed_dtheta / ds_dtheta;

        // 加速度: d²p/dt² = scale * (d²p/dθ² * (dθ/dt)² + dp/dθ * d²θ/dt²)
        double ax = scale * (ddxr * dtheta_dt * dtheta_dt + dxr * d2theta_dt2);
        double ay = scale * (ddyr * dtheta_dt * dtheta_dt + dyr * d2theta_dt2);
        cmd_.acceleration.x = ax;
        cmd_.acceleration.y = ay;
        cmd_.acceleration.z = 0;

        // Jerk 设为0 (对无人机已足够，精确三阶导过于复杂)
        cmd_.jerk.x = 0;
        cmd_.jerk.y = 0;
        cmd_.jerk.z = 0;

        ROS_INFO_THROTTLE(2.0, "[TestTraj] Heart: t=%.1f θ=%.2f pos=(%.2f,%.2f,%.2f) vel=(%.2f,%.2f) |v|=%.3f",
            t, theta, cmd_.position.x, cmd_.position.y, cmd_.position.z,
            vx, vy, sqrt(vx*vx + vy*vy));
    }

    // ===================== 成员变量 =====================
    ros::Subscriber odom_sub_, start_sub_, stop_sub_, shape_sub_;
    ros::Publisher cmd_pub_;
    ros::Publisher des_path_pub_, real_path_pub_;
    ros::Publisher error_pub_;
    ros::Publisher des_marker_pub_, real_marker_pub_;
    ros::Timer timer_;

    nav_msgs::Odometry odom_;
    quadrotor_msgs::PositionCommand cmd_;
    nav_msgs::Path des_path_, real_path_;

    std::string shape_;
    double radius_, side_, height_, period_, speed_;
    double center_x_, center_y_;
    double yaw_;
    double omega_;
    double heart_size_;

    // 爱心弧长参数化
    static const int HEART_TABLE_SIZE_ = 4096;
    std::vector<double> arclen_table_;
    double heart_total_arclen_ = 0.0;

    bool has_odom_ = false;
    bool running_ = false;
    bool hover_set_ = false;
    Eigen::Vector3d hover_pos_;
    ros::Time start_time_;
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "test_traj_node");
    ros::NodeHandle nh("~");

    TestTrajectory test(nh);

    ros::spin();
    return 0;
}
