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
boost::shared_mutex mutex_config;

void dr_callback(perception_kcf::LandpadDetConfig &config, uint32_t level) {
  boost::unique_lock<boost::shared_mutex> lock(mutex_config);
  global_landpad_det_len = config.landpad_det_len;
  ROS_INFO("Reconfigure Request: landpad_det_len (used as marker size) = %f", global_landpad_det_len);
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
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "markers_id43_det");
    ros::NodeHandle nh("~");
    image_transport::ImageTransport it(nh);

    std::string camera_topic, camera_info;
    int uav_id;
    int window_size = 10; // 滑动窗口大小，默认为 10
    int target_id = 19; // Target ID to detect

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
    
    // Get target ID param
    if (nh.getParam("target_id", target_id))
    {
        ROS_INFO("target_id %d", target_id);
    }
    else
    {
        ROS_INFO("target_id default to 43");
    }

    dynamic_reconfigure::Server<perception_kcf::LandpadDetConfig> server;
    dynamic_reconfigure::Server<perception_kcf::LandpadDetConfig>::CallbackType f;

    f = boost::bind(&dr_callback, _1, _2);
    server.setCallback(f);

    position_pub = nh.advertise<geometry_msgs::PoseStamped>("/uav" + std::to_string(uav_id) + "/object_detection/landpad_det", 10);
    position_map_pub = nh.advertise<geometry_msgs::PoseStamped>("/uav" + std::to_string(uav_id) + "/object_detection/landpad_det_map", 10);
    status_pub = nh.advertise<std_msgs::Bool>("/uav" + std::to_string(uav_id) + "/object_detection/landpad_det_status", 10);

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
        
        // Dynamic reconfigure init
        {
            boost::unique_lock<boost::shared_mutex> lock(mutex_config);
            global_landpad_det_len = landpad_det_len; 
        }
    } else {
         // Dummy defaults to prevent crash if file missing, but functionality will be broken
         fx=369.502083; fy=369.502083; cx=640; cy=360; k1=0; k2=0; p1=0; p2=0; k3=0; landpad_det_len=0.1;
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
    // Initialize last_pose
    last_pose.pose.orientation.w = 1.0;
    last_pose.header.frame_id = "iris_0/camera_link";
    
    // Sliding Window History
    std::deque<geometry_msgs::Pose> pose_history;

    // 切换标志位，是否检测
    bool switch_state = is_suspanded;

    tf::TransformListener listener;

    // 节点运行频率： 20hz 【视觉端解算频率大概为20HZ】
    ros::Rate loopRate(30);
    
    while (ros::ok())
    {
        ros::spinOnce();
        if (!getImageStatus() && ros::ok())
        {
            ROS_INFO_THROTTLE(5.0, "Waiting for image");
            continue;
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
            {
                boost::shared_lock<boost::shared_mutex> lock(mutex_config);
                landpad_det_len = global_landpad_det_len;
            }

            ros::Time current_image_time;
            {
                boost::unique_lock<boost::shared_mutex> lockImageCallback(mutex_image_callback);
                img = cam_image_copy.clone();
                current_image_time = cam_image_time;
            }

            clock_t start = clock();

            //------------------调用ArUco Marker库对图像进行识别--------------
            std::vector<int> markerids_deted;
            vector<vector<Point2f>> markerCorners_deted, rejectedCandidate;

            Ptr<cv::aruco::DetectorParameters> parameters = cv::aruco::DetectorParameters::create();
            
            // ---------------- 参数调优 ----------------
            // 1. 基础过滤
            parameters->minMarkerPerimeterRate = 0.04; // 允许检测更小的码
            parameters->polygonalApproxAccuracyRate = 0.03;
            parameters->maxErroneousBitsInBorderRate = 0.3; // 允许边框有一定的错误
            
            // 2. 开启亚像素细化 (关键优化：减少抖动)
            parameters->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX; 
            parameters->cornerRefinementWinSize = 3; // 稍微增大窗口
            
            // 3. (可选) 如果光照复杂，可以调整阈值窗口
            // parameters->adaptiveThreshWinSizeMin = 3;
            // parameters->adaptiveThreshWinSizeMax = 23;
            // parameters->adaptiveThreshConstant = 7;
            
            cv::aruco::detectMarkers(img, dictionary, markerCorners_deted, markerids_deted, parameters, rejectedCandidate);

            
            // Filter Specific ID
            int found_idx = -1;
            for(size_t i=0; i<markerids_deted.size(); ++i) {
                if(markerids_deted[i] == target_id) {
                    found_idx = i;
                    break;
                }
            }
            
            std_msgs::Bool detected_status;
            
            // 可视化所有检测到的二维码及其ID
            if (!markerids_deted.empty())
            {
                aruco::drawDetectedMarkers(img, markerCorners_deted, markerids_deted);
            }

            if (found_idx >= 0)
            {
                // Create single vector for PnP
                vector<vector<Point2f>> markerCorners;
                markerCorners.push_back(markerCorners_deted[found_idx]);

                // 批量解算 PnP - 直接使用真实尺寸
                vector<Vec3d> rvecs, tvecs;
                aruco::estimatePoseSingleMarkers(markerCorners, landpad_det_len, camera_matrix, distortion_coefficients, rvecs, tvecs);
                ROS_INFO_THROTTLE(10.0, "landpad_det_len: %f", landpad_det_len);
                // Draw Axis for the specific marker
                aruco::drawAxis(img, camera_matrix, distortion_coefficients, rvecs[0], tvecs[0], landpad_det_len * 0.5f);

                // Convert to Pose
                cv::Mat rotation_matrix;
                cv::Rodrigues(rvecs[0], rotation_matrix);
                Eigen::Matrix3d R_c_m; 
                cv::cv2eigen(rotation_matrix, R_c_m);
                Eigen::Quaterniond q(R_c_m);
                q.normalize();

                // 将解算后的位置发给控制端
                pose_now.header.stamp = current_image_time;
                pose_now.header.frame_id = "iris_0/camera_link"; 
                
                pose_now.pose.position.x = tvecs[0][0];
                pose_now.pose.position.y = tvecs[0][1];
                pose_now.pose.position.z = tvecs[0][2];
                pose_now.pose.orientation.w = q.w();
                pose_now.pose.orientation.x = q.x();
                pose_now.pose.orientation.y = q.y();
                pose_now.pose.orientation.z = q.z();
                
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
            // 找不到就使用历史值
            else
            {
                pose_now = last_pose;
                pose_now.header.stamp = ros::Time::now();
                detected_status.data = false;
            }
            status_pub.publish(detected_status);

            if (detected_status.data)
            {
                position_pub.publish(pose_now);
            
                // 转换到 map 坐标系
                geometry_msgs::PoseStamped pose_map;
                try {
                    // 使用图像的真实时间戳
                    geometry_msgs::PoseStamped pose_in_tf = pose_now;

                    if (!pose_in_tf.header.frame_id.empty()) {
                        // 等待变换可用（稍微给一点等待时间，防止TF稍滞后）
                        if (listener.waitForTransform("map", pose_in_tf.header.frame_id, pose_in_tf.header.stamp, ros::Duration(0.1))) {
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
