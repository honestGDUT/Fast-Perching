#include <time.h>
#include <fstream>
#include <iostream>
#include <math.h>
#include <pthread.h>
#include <thread>
#include <chrono>
#include <numeric>
#include <boost/thread/mutex.hpp>
#include <boost/thread/shared_mutex.hpp>
#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Geometry>

// ros头文件
#include <ros/ros.h>
#include <yaml-cpp/yaml.h>
#include <ros/package.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>

#include <dynamic_reconfigure/server.h>
#include <perception_kcf/LandpadDetConfig.h>

#include <deque>

#include <tf/transform_listener.h>

// opencv头文件
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/aruco/dictionary.hpp>
#include <opencv2/aruco/charuco.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

// topic 头文件
#include <geometry_msgs/Point.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Pose.h>
#include <std_msgs/Bool.h>
#include <std_msgs/Int8.h>

using namespace std;
using namespace cv;

// 输入图像
image_transport::Subscriber image_subscriber;
// 输入开关量
ros::Subscriber switch_subscriber;
// 发布目标在相机下到位姿
ros::Publisher position_pub;
// 发布目标在map坐标系下到位姿
ros::Publisher position_map_pub;
// 发布检测状态
ros::Publisher status_pub;
// 发布检测类型 (1: Big, -1: Small, 0: None)
ros::Publisher type_pub;
// 发布识别后的图像
image_transport::Publisher landpad_pub;

//-------------VISION-----------
Mat img;
geometry_msgs::PoseStamped pose_now;

double calculation_time;

// 相机话题中的图像同步相关变量
int frame_width, frame_height;
cv::Mat cam_image_copy;
ros::Time cam_image_time; // Store image timestamp
boost::shared_mutex mutex_image_callback;
bool image_status = false;
boost::shared_mutex mutex_image_status;

// 接收消息，允许暂停检测
bool is_suspanded = false;

// Global variable for dynamic reconfigure
double global_landpad_det_len = 0.35;
double global_small_marker_len = 0.07;
double global_marker_gap = 0.0;
boost::shared_mutex mutex_config;

void dr_callback(perception_kcf::LandpadDetConfig &config, uint32_t level) {
  boost::unique_lock<boost::shared_mutex> lock(mutex_config);
  global_landpad_det_len = config.landpad_det_len;
  global_small_marker_len = config.small_marker_len;
  global_marker_gap = config.marker_gap;
  ROS_INFO("Reconfigure Request: Big=%.3f, Small=%.3f, Gap=%.3f", 
           global_landpad_det_len, global_small_marker_len, global_marker_gap);
}

// 图像接收回调函数，接收web_cam的话题，并将图像保存在cam_image_copy中
void cameraCallback(const sensor_msgs::ImageConstPtr &msg)
{
    cv_bridge::CvImagePtr cam_image;

    try
    {
        cam_image = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    }
    catch (cv_bridge::Exception &e)
    {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return;
    }

    if (cam_image)
    {
        {
            boost::unique_lock<boost::shared_mutex> lockImageCallback(mutex_image_callback);
            cam_image_copy = cam_image->image.clone();
            cam_image_time = msg->header.stamp; // Capture timestamp
        }
        {
            boost::unique_lock<boost::shared_mutex> lockImageStatus(mutex_image_status);
            image_status = true;
        }
        frame_width = cam_image->image.size().width;
        frame_height = cam_image->image.size().height;
    }
    return;
}

// 用此函数查看是否收到图像话题
bool getImageStatus(void)
{
    boost::shared_lock<boost::shared_mutex> lock(mutex_image_status);
    return image_status;
}

void switchCallback(const std_msgs::Bool::ConstPtr &msg)
{
    is_suspanded = !(bool)msg->data;
    // cout << is_suspanded << endl;
}

// 根据id，方法该二维码的边长，landpad的原点
// gap: 大二维码边缘与小二维码边缘之间的物理间距 (米)
inline float idToPosition(int id, double id_to8_t[3], float big_len, float small_len, float gap)
{
    float current_len = 0;

    // 基础偏移量 = 大码半径 + 间隙 + 小码半径
    float offset_dist = big_len / 2.0 + gap + small_len / 2.0;

    switch (id)
    {
    case 19:
    case 43:
        current_len = big_len;
        id_to8_t[0] = 0.;
        id_to8_t[1] = 0.;
        id_to8_t[2] = 0.;
        break;
    case 1: // 左上 
        id_to8_t[0] = -offset_dist;
        id_to8_t[1] = offset_dist;
        id_to8_t[2] = 0.;
        current_len = small_len;
        break;
    case 2: // 左下
        id_to8_t[0] = -offset_dist;
        id_to8_t[1] = -offset_dist;
        id_to8_t[2] = 0.;
        current_len = small_len;
        break;
    case 3: // 右下
        id_to8_t[0] = offset_dist;
        id_to8_t[1] = -offset_dist;
        id_to8_t[2] = 0.;
        current_len = small_len;
        break;
    case 4: // 右上
        id_to8_t[0] = offset_dist;
        id_to8_t[1] = offset_dist;
        id_to8_t[2] = 0.;
        current_len = small_len;
        break;
    }
    return current_len;
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "landpad_det");
    ros::NodeHandle nh("~");
    image_transport::ImageTransport it(nh);

    std::string camera_topic, camera_info;
    int uav_id;
    int window_size = 10; // 滑动窗口大小，默认为 10
    if (nh.getParam("camera_topic", camera_topic))
    {
        ROS_INFO("camera_topic is %s", camera_topic.c_str());
    }
    else
    {
        camera_topic = "/iris_0/camera/image_raw";
        ROS_WARN("didn't find parameter camera_topic, and camera_topic set to %s", camera_topic.c_str());
    }

    if (nh.getParam("camera_info", camera_info))
    {
        ROS_INFO("camera_info is %s", camera_info.c_str());
    }
    else
    {
        camera_info = "camera_param.yaml";
        ROS_WARN("didn't find parameter camera_info, and camera_info set to %s", camera_info.c_str());
    }

    if (nh.getParam("uav_id", uav_id))
    {
        ROS_INFO("uav_id %d", uav_id);
    }
    else
    {
        uav_id = 1; // Default to 1
        ROS_WARN("didn't find parameter uav_id, default to 1");
    }

    if (nh.getParam("window_size", window_size))
    {
        ROS_INFO("window_size %d", window_size);
    }
    else
    {
        ROS_WARN("didn't find parameter window_size, default to 10");
    }

    dynamic_reconfigure::Server<perception_kcf::LandpadDetConfig> server;
    dynamic_reconfigure::Server<perception_kcf::LandpadDetConfig>::CallbackType f;

    f = boost::bind(&dr_callback, _1, _2);
    server.setCallback(f);

    position_pub = nh.advertise<geometry_msgs::PoseStamped>("/uav" + std::to_string(uav_id) + "/object_detection/landpad_det", 10);
    position_map_pub = nh.advertise<geometry_msgs::PoseStamped>("/uav" + std::to_string(uav_id) + "/object_detection/landpad_det_map", 10);
    status_pub = nh.advertise<std_msgs::Bool>("/uav" + std::to_string(uav_id) + "/object_detection/landpad_det_status", 10);
    type_pub = nh.advertise<std_msgs::Int8>("/uav" + std::to_string(uav_id) + "/object_detection/landpad_det_type", 10);

    // 接收开关话题
    switch_subscriber = nh.subscribe("/uav" + std::to_string(uav_id) + "/switch/landpad_det", 10, switchCallback);

    // 接收图像的话题
    image_subscriber = it.subscribe(camera_topic.c_str(), 1, cameraCallback);
    // 发布ArUco检测结果的话题
    landpad_pub = it.advertise("/uav" + std::to_string(uav_id) + "/camera/rgb/image_landpad_det", 1);

    sensor_msgs::ImagePtr msg_ellipse;

    std::string ros_path = ros::package::getPath("perception_kcf");

    // 读取参数文档camera_param.yaml中的参数值；
    YAML::Node camera_config;
    std::string config_path = camera_info;
    
    // 如果传入的是文件名而不是绝对路径，尝试从config目录下寻找
    if (camera_info.front() != '/') {
        std::string potential_path = ros_path + "/config/" + camera_info;
        std::ifstream fin(potential_path);
        if (fin.good()) {
            config_path = potential_path;
            ROS_INFO("Found camera config at %s", config_path.c_str());
        } else {
             ROS_WARN("Could not find camera config at %s, trying CWD", potential_path.c_str());
        }
        fin.close();
    }
    
    try {
        camera_config = YAML::LoadFile(config_path);
    } catch(const YAML::Exception& e) {
         ROS_ERROR("Failed to load camera info from %s: %s", config_path.c_str(), e.what());
    }
    double fx, fy, cx, cy, k1, k2, p1, p2, k3, landpad_det_len;
    
    // Assign defaults or read
    if (!camera_config.IsNull()) {
        fx = camera_config["fx"].as<double>();
        fy = camera_config["fy"].as<double>();
        cx = camera_config["x0"].as<double>();
        cy = camera_config["y0"].as<double>();
        k1 = camera_config["k1"].as<double>();
        k2 = camera_config["k2"].as<double>();
        p1 = camera_config["p1"].as<double>();
        p2 = camera_config["p2"].as<double>();
        k3 = camera_config["k3"].as<double>();
        landpad_det_len = camera_config["landpad_det_len"].as<double>();
        double small_len = 0.07;
        double gap = 0.0;
        if (camera_config["small_marker_len"]) small_len = camera_config["small_marker_len"].as<double>();
        if (camera_config["marker_gap"]) gap = camera_config["marker_gap"].as<double>();
        
        // Dynamic reconfigure init
        {
            boost::unique_lock<boost::shared_mutex> lock(mutex_config);
            global_landpad_det_len = landpad_det_len; 
            global_small_marker_len = small_len;
            global_marker_gap = gap;
        }
    } else {
         // Dummy defaults to prevent crash if file missing, but functionality will be broken
         fx=500; fy=500; cx=320; cy=240; k1=0; k2=0; p1=0; p2=0; k3=0; landpad_det_len=0.1;
         ROS_ERROR("Camera config is null, using defaults!");
    }

    //--------------------------相机参数赋值---------------------
    // 相机内参
    Mat camera_matrix;
    camera_matrix = cv::Mat(3, 3, CV_64FC1, cv::Scalar::all(0));
    camera_matrix.ptr<double>(0)[0] = fx;
    camera_matrix.ptr<double>(0)[2] = cx;
    camera_matrix.ptr<double>(1)[1] = fy;
    camera_matrix.ptr<double>(1)[2] = cy;
    camera_matrix.ptr<double>(2)[2] = 1.0f;
    // 相机畸变参数k1 k2 p1 p2 k3
    Mat distortion_coefficients;
    distortion_coefficients = cv::Mat(5, 1, CV_64FC1, cv::Scalar::all(0));
    distortion_coefficients.ptr<double>(0)[0] = k1;
    distortion_coefficients.ptr<double>(1)[0] = k2;
    distortion_coefficients.ptr<double>(2)[0] = p1;
    distortion_coefficients.ptr<double>(3)[0] = p2;
    distortion_coefficients.ptr<double>(4)[0] = k3;

    // ArUco Marker字典选择以及旋转向量和评议向量初始化
    Ptr<cv::aruco::Dictionary> dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_250);

    // 旋转向量，转移向量
    vector<double> rv(3), tv(3);
    // 旋转向量，转移向量
    cv::Mat rvec(rv), tvec(tv);
    
    // History
    geometry_msgs::PoseStamped last_pose;
    // float last_x(0), last_y(0), last_z(0), last_yaw(0), last_az(0), last_ay(0), last_ax(0), last_qx(0), last_qy(0), last_qz(0), last_qw(0);
    // Initialize last_pose
    last_pose.pose.orientation.w = 1.0;
    last_pose.header.frame_id = "iris_0/camera_link";
    
    // Sliding Window History
    std::deque<geometry_msgs::Pose> pose_history;

    // 切换标志位，是否检测
    bool switch_state = is_suspanded;

    tf::TransformListener listener;

    // 节点运行频率： 高一点以跟上摄像头的 110fps 帧率 （比如设置为150hz，实际速度受限于相机的回调）
    ros::Rate loopRate(150);
    
    while (ros::ok())
    {
        ros::spinOnce();
        if (!getImageStatus() && ros::ok())
        {
            ROS_INFO_THROTTLE(5.0, "Waiting for image");
            continue;
        }

        {
            boost::unique_lock<boost::shared_mutex> lockImageStatus(mutex_image_status);
            image_status = false; // Reset status so we wait for the next frame
        }

        ROS_INFO_THROTTLE(10.0, "RUNNING ...");

        if (switch_state != is_suspanded)
        {
            switch_state = is_suspanded;
            if (!is_suspanded)
            {
                ROS_INFO("Start Detection");
            }
            else
            {
                ROS_INFO("Stop Detection");
            }
        }

        if (!is_suspanded)
        {
            // Sync with dynamic reconfigure
            double current_big_len, current_small_len, current_gap;
            {
                boost::shared_lock<boost::shared_mutex> lock(mutex_config);
                current_big_len = global_landpad_det_len;
                current_small_len = global_small_marker_len;
                current_gap = global_marker_gap;
            }

            ros::Time current_image_time;
            {
                boost::unique_lock<boost::shared_mutex> lockImageCallback(mutex_image_callback);
                img = cam_image_copy.clone();
                current_image_time = cam_image_time;
            }

            clock_t start = clock();

            //------------------调用ArUco Marker库对图像进行识别--------------
            std::vector<int> markerids, markerids_deted;
            vector<vector<Point2f>> markerCorners, markerCorners_deted, rejectedCandidate;

            Ptr<cv::aruco::DetectorParameters> parameters = cv::aruco::DetectorParameters::create();
            
            // ---------------- 参数调优以允许更远距离检测 ----------------
            // 减小最小标记周长比例（默认0.03），允许检测图像中更小的二维码
            parameters->minMarkerPerimeterRate = 0.01; 
            // 稍微放宽多边形近似精度 -> 改回更严格的值，防止大码吞小码
            parameters->polygonalApproxAccuracyRate = 0.03;
            // 减小角点细化窗口，避免远距离小目标时的过度平滑
            parameters->cornerRefinementWinSize = 3; 
            // 降低错误的边框位容忍度
            parameters->maxErroneousBitsInBorderRate = 0.3; 
            // 如果只有一种尺寸的二维码，关闭角点细化可能会更稳定，但这里不建议
            
            cv::aruco::detectMarkers(img, dictionary, markerCorners_deted, markerids_deted, parameters, rejectedCandidate);

            // 如果检测到二维码，进行筛选和融合
            // 策略：优先使用大二维码 (19, 43)。如果大码不可见，则融合所有可见的小二维码 (1, 2, 3, 4) 来减少PnP噪声。
            
            bool big_marker_found = false;
            // 1. 先找大码
            int big_ids[] = {19, 43};
            for (int target_id : big_ids) {
                for(size_t i=0; i<markerids_deted.size(); ++i) {
                    if(markerids_deted[i] == target_id) {
                        markerCorners.clear(); // 清空，确保只处理这一个
                        markerids.clear();
                        markerCorners.push_back(markerCorners_deted[i]);
                        markerids.push_back(markerids_deted[i]);
                        big_marker_found = true;
                        break; 
                    }
                }
                if(big_marker_found) break;
            }

            // 2. 如果没找到大码，收集所有小码
            if (!big_marker_found) {
                int small_ids[] = {1, 2, 3, 4};
                for (int target_id : small_ids) {
                    for(size_t i=0; i<markerids_deted.size(); ++i) {
                        if(markerids_deted[i] == target_id) {
                            markerCorners.push_back(markerCorners_deted[i]);
                            markerids.push_back(markerids_deted[i]);
                            // 注意：这里不 break，继续找下一个小码
                        }
                    }
                }
            }
            
            // 不同到id有着不同的大小参数
            std_msgs::Bool detected_status;
            std_msgs::Int8 type_msg;
            type_msg.data = 0; // Default none
            
            // 可视化所有检测到的二维码及其ID
            if (!markerids_deted.empty())
            {
                aruco::drawDetectedMarkers(img, markerCorners_deted, markerids_deted);
            }

            if (!markerids.empty())
            {
                // Set type
                type_msg.data = big_marker_found ? 1 : -1;

                // 计算当前使用的真实尺寸 (只需取第一个，因为逻辑保证了同批次 marker 尺寸一致)
                double id_to8_t_dummy[3];
                // 传入具体的尺寸参数
                float current_marker_len = idToPosition(markerids[0], id_to8_t_dummy, current_big_len, current_small_len, current_gap);
                
                // 批量解算 PnP - 直接使用真实尺寸
                vector<Vec3d> rvecs, tvecs;
                aruco::estimatePoseSingleMarkers(markerCorners, current_marker_len, camera_matrix, distortion_coefficients, rvecs, tvecs);
                
                // 用于积累融合结果
                Eigen::Vector3d avg_pos(0,0,0);
                Eigen::Vector4d avg_quat(0,0,0,0); // w, x, y, z
                
                // 第一个四元数用于对齐符号
                Eigen::Quaterniond q_base;
                bool first_valid = true;

                int valid_cnt = 0;

                for (size_t i = 0; i < markerids.size(); ++i) 
                {
                    // 绘制 axis
                    aruco::drawAxis(img, camera_matrix, distortion_coefficients, rvecs[i], tvecs[i], current_marker_len * 0.5f);

                    // --- 将当前 marker 的 pose 转换到 Landpad 中心 ---
                    
                    // 1. 获取当前 marker 到中心的 Ideal Offset (在 Board 坐标系下)
                    double id_to8_t[3];
                    idToPosition(markerids[i], id_to8_t, current_big_len, current_small_len, current_gap); // 此时会根据 ID 填充 id_to8_t
                    
                    // 打印偏移量到终端
                    ROS_INFO_THROTTLE(1.0, "[Marker %d] Offset to Center -> X: %.3f, Y: %.3f", 
                                      markerids[i], id_to8_t[0], id_to8_t[1]);

                    // 2. 构建旋转矩阵 R_c_m (Camera -> Marker)
                    cv::Mat rotation_matrix;
                    cv::Rodrigues(rvecs[i], rotation_matrix);
                    Eigen::Matrix3d R_c_m; // Camera frame to Marker frame orientation? 
                    // OpenCV rvec 是将点从 Pattern 坐标系转到 Camera 坐标系: P_c = R * P_m + T
                    // 也就是说 R 是 Marker(World) 到 Camera 的旋转 (如果 Marker 自身是对齐的)
                    cv::cv2eigen(rotation_matrix, R_c_m);
                    
                    Eigen::Vector3d T_c_m(tvecs[i][0], tvecs[i][1], tvecs[i][2]);

                    // 3. 计算中心位置 P_c_center = P_c_marker + R * Offset_vector
                    // idToPosition 返回的是 "marker 原点相对于 landpad 中心" 的位移向量 V_offset (Frame: Landpad)
                    // 所以 P_center = P_marker - R * V_offset
                    // 注意：代码里 id_to8_t 的正负号定义看似是 Center 相对于 Marker 的反向，需核对。
                    // 原始代码: id_8_t = rotation_matrix * id_to8_t_mat + vec_t_mat;
                    // 这意味着 P_center_in_cam = R * V_offset_in_marker + T_marker_in_cam
                    // 所以 id_to8_t 存储的是 "Landpad中心 在 Marker坐标系下的位置"
                    
                    Eigen::Vector3d V_offset(id_to8_t[0], id_to8_t[1], id_to8_t[2]);
                    Eigen::Vector3d P_center = R_c_m * V_offset + T_c_m;

                    // 累加位置
                    avg_pos += P_center;

                    // 累加四元数
                    Eigen::Quaterniond q(R_c_m);
                    q.normalize();
                    
                    if (first_valid) {
                        q_base = q;
                        avg_quat = Eigen::Vector4d(q.w(), q.x(), q.y(), q.z());
                        first_valid = false;
                    } else {
                        // 符号对齐
                        if (q.dot(q_base) < 0.0) {
                            avg_quat += Eigen::Vector4d(-q.w(), -q.x(), -q.y(), -q.z());
                        } else {
                            avg_quat += Eigen::Vector4d(q.w(), q.x(), q.y(), q.z());
                        }
                    }
                    valid_cnt++;
                }

                if (valid_cnt > 0) {
                    avg_pos /= valid_cnt;
                    avg_quat /= valid_cnt;
                    avg_quat.normalize(); 
                    // Eigen::Vector4d normalized back to Quaternion
                    Eigen::Quaterniond q_final(avg_quat[0], avg_quat[1], avg_quat[2], avg_quat[3]);

                    // [EXPERIMENT] 采样小码时，打印融合后的 Z 以对比
                    // float current_marker_len = landpad_det_len * scale;
                    // ROS_INFO_THROTTLE(1.0, "[CALIB] ID: %d | Used Len: %.4f m | Vision Z: %.4f m", markerids[0], current_marker_len, tvecs[0][2]);

                    // 将解算后的位置发给控制端
                    pose_now.header.stamp = current_image_time;
                    pose_now.header.frame_id = "iris_0/camera_link"; 
                    
                    pose_now.pose.position.x = avg_pos.x();
                    pose_now.pose.position.y = avg_pos.y();
                    pose_now.pose.position.z = avg_pos.z();
                    pose_now.pose.orientation.w = q_final.w();
                    pose_now.pose.orientation.x = q_final.x();
                    pose_now.pose.orientation.y = q_final.y();
                    pose_now.pose.orientation.z = q_final.z();
                    
                    detected_status.data = true;

                    // ----------------------------------------------------
                    // 滑动窗口滤波 (针对最终融合后的 Only Pose)
                    // ----------------------------------------------------
                    pose_history.push_back(pose_now.pose);
                    if (pose_history.size() > window_size) pose_history.pop_front();

                    double sum_x = 0, sum_y = 0, sum_z = 0;
                    double sum_qx = 0, sum_qy = 0, sum_qz = 0, sum_qw = 0;
                    
                    Eigen::Quaterniond q_hist_base;
                    if (!pose_history.empty()) {
                         q_hist_base = Eigen::Quaterniond(pose_history.front().orientation.w,
                                                          pose_history.front().orientation.x,
                                                          pose_history.front().orientation.y,
                                                          pose_history.front().orientation.z);
                    }

                    for (const auto& p : pose_history)
                    {
                        sum_x += p.position.x;
                        sum_y += p.position.y;
                        sum_z += p.position.z;

                        Eigen::Quaterniond q_curr(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z);
                        if (q_curr.dot(q_hist_base) < 0.0) q_curr.coeffs() = -q_curr.coeffs();
                        
                        sum_qx += q_curr.x();
                        sum_qy += q_curr.y();
                        sum_qz += q_curr.z();
                        sum_qw += q_curr.w();
                    }

                    int n = pose_history.size();
                    pose_now.pose.position.x = sum_x / n;
                    pose_now.pose.position.y = sum_y / n;
                    pose_now.pose.position.z = sum_z / n;

                    Eigen::Quaterniond q_avg_hist(sum_qw, sum_qx, sum_qy, sum_qz);
                    q_avg_hist.normalize();

                    pose_now.pose.orientation.x = q_avg_hist.x();
                    pose_now.pose.orientation.y = q_avg_hist.y();
                    pose_now.pose.orientation.z = q_avg_hist.z();
                    pose_now.pose.orientation.w = q_avg_hist.w();
                    
                    last_pose = pose_now;
                }
            }
            // 找不到就使用历史值
            else
            {
                // 如果丢失目标，通常也会清除或维持历史，这里维持上一帧值
                // 也可以选择清空滑动窗口，防止重新检测到时受到很久以前数据的影响
                // pose_history.clear(); // 取决于需求，这里暂时不清空，或者丢失久了再清空
                
                pose_now = last_pose;
                pose_now.header.stamp = ros::Time::now();
                detected_status.data = false;
                type_msg.data = 0;
                // Keep values from last_pose
            }
            status_pub.publish(detected_status);
            type_pub.publish(type_msg);

            if (detected_status.data)
            {
                position_pub.publish(pose_now);
            
                // 转换到 map 坐标系
                geometry_msgs::PoseStamped pose_map;
                try {
                    // 使用图像的真实时间戳
                    geometry_msgs::PoseStamped pose_in_tf = pose_now;

                    if (!pose_in_tf.header.frame_id.empty()) {
                        // 等待变换可用（稍微给一点等待时间，防止TF滞后导致丢帧，但不要过长以免卡死线程）
                        if (listener.waitForTransform("map", pose_in_tf.header.frame_id, pose_in_tf.header.stamp, ros::Duration(0.005))) {
                            listener.transformPose("map", pose_in_tf, pose_map);
                            position_map_pub.publish(pose_map);
                        } else {
                            // Fallback: 如果指定时间戳的变换不存在，可能是时间差太大或丢包，降级使用最新变换
                            ROS_WARN_THROTTLE(2.0, "TF not available for exact timestamp, falling back to latest.");
                            pose_in_tf.header.stamp = ros::Time(0);
                            if(listener.canTransform("map", pose_in_tf.header.frame_id, ros::Time(0))){
                                listener.transformPose("map", pose_in_tf, pose_map);
                                // 还原时间戳以保持下游使用一致
                                pose_map.header.stamp = pose_now.header.stamp;
                                position_map_pub.publish(pose_map);
                            }
                        }
                    }
                } catch (tf::TransformException &ex) {
                    ROS_ERROR_THROTTLE(1.0, "Transform error: %s", ex.what());
                }
            }

            // 计算算法运行时间
            clock_t finish = clock();
            calculation_time = (finish - start) / 1000;

            msg_ellipse = cv_bridge::CvImage(std_msgs::Header(), "bgr8", img).toImageMsg();
            landpad_pub.publish(msg_ellipse);
        }

        loopRate.sleep();
    }
}
