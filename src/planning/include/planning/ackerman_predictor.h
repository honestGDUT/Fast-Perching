#pragma once

#include <eigen3/Eigen/Eigen>
#include <vector>
#include <tuple>
#include <iostream>
#include <cmath>

namespace planning {

// 阿克曼小车状态结构体
struct AckermannState {
    Eigen::Vector3d pos;     // 质心世界系位置
    double yaw;              // 航向角
    double v;                // 纵向速度
    double delta;            // 前轮等效转向角
    double a;                // 纵向加速度
    double L;                // 小车轴距
    
    AckermannState() : pos(0,0,0), yaw(0), v(0), delta(0), a(0), L(0.5) {}
};

class AckermannPredictor {
public:
    AckermannPredictor();
    ~AckermannPredictor() = default;

    // 初始化函数：配置小车轴距、预测参数
    void init(double wheelbase);

    // 前向预测函数：输入当前状态、预测时长、步长，输出离散的状态序列
    // 返回值包含时间和对应的 (pos, vel, acc, yaw)
    void predict(const AckermannState& start_state, double T, double dt,
                 std::vector<double>& t_seq,
                 std::vector<Eigen::Vector3d>& p_seq,
                 std::vector<Eigen::Vector3d>& v_seq,
                 std::vector<Eigen::Vector3d>& a_seq,
                 std::vector<double>& yaw_seq);

    // 8阶多项式拟合函数
    // 输入离散时间和对应的一维数值序列，输出 9 个系数 (从 0 次到 8 次)
    Eigen::VectorXd fitPolynomial8(const std::vector<double>& t_seq, const std::vector<double>& data_seq);

    // 任意时刻状态查询相关数据（基于预测结果或拟合结果），具体可通过 TargetPlatform 查询
    
private:
    double wheelbase_;
};

} // namespace planning
