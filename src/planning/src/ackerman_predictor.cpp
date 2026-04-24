#include "planning/ackerman_predictor.h"
#include <cmath>

namespace planning {

AckermannPredictor::AckermannPredictor() : wheelbase_(0.5) {}

void AckermannPredictor::init(double wheelbase) {
    wheelbase_ = wheelbase;
}

void AckermannPredictor::predict(const AckermannState& start_state, double T, double dt,
                                 std::vector<double>& t_seq,
                                 std::vector<Eigen::Vector3d>& p_seq,
                                 std::vector<Eigen::Vector3d>& v_seq,
                                 std::vector<Eigen::Vector3d>& a_seq,
                                 std::vector<double>& yaw_seq) {
    int N = static_cast<int>(T / dt) + 1;
    t_seq.reserve(N);
    p_seq.reserve(N);
    v_seq.reserve(N);
    a_seq.reserve(N);
    yaw_seq.reserve(N);

    // Initial state
    double t = 0.0;
    AckermannState current = start_state;

    for (int i = 0; i < N; ++i) {
        t_seq.push_back(t);
        p_seq.push_back(current.pos);
        
        // Velocity vector
        Eigen::Vector3d v_vec(current.v * cos(current.yaw),
                              current.v * sin(current.yaw),
                              0.0);
        v_seq.push_back(v_vec);
        
        // Compute current acceleration (CTRV model + long. acc)
        double a_lon = current.a;
        double a_lat = (current.v * current.v / wheelbase_) * tan(current.delta); // v^2 * kappa
        
        Eigen::Vector3d a_vec(a_lon * cos(current.yaw) - a_lat * sin(current.yaw),
                              a_lon * sin(current.yaw) + a_lat * cos(current.yaw),
                              0.0);
        a_seq.push_back(a_vec);
        
        yaw_seq.push_back(current.yaw);

        // Step forward using Euler integration or higher
        // Using CTRV (Constant Turn Rate and Velocity/Accel) - Euler for simplicity
        current.pos.x() += v_vec.x() * dt;
        current.pos.y() += v_vec.y() * dt;
        current.v += current.a * dt;
        current.yaw += (current.v / wheelbase_) * tan(current.delta) * dt;

        t += dt;
    }

    // --- 滑动窗口滤波 ---
    const int win = 5; // 窗口大小，可调
    // v_seq
    for (size_t i = 0; i < v_seq.size(); ++i) {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        int count = 0;
        for (int j = std::max<int>(0, i - win); j <= std::min<int>(v_seq.size() - 1, i + win); ++j) {
            sum += v_seq[j];
            count++;
        }
        v_seq[i] = sum / count;
    }
    // a_seq
    for (size_t i = 0; i < a_seq.size(); ++i) {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        int count = 0;
        for (int j = std::max<int>(0, i - win); j <= std::min<int>(a_seq.size() - 1, i + win); ++j) {
            sum += a_seq[j];
            count++;
        }
        a_seq[i] = sum / count;
    }
    // yaw_seq
    for (size_t i = 0; i < yaw_seq.size(); ++i) {
        double sum = 0.0;
        int count = 0;
        for (int j = std::max<int>(0, i - win); j <= std::min<int>(yaw_seq.size() - 1, i + win); ++j) {
            double dyaw = yaw_seq[j] - yaw_seq[i];
            if (dyaw > M_PI) dyaw -= 2 * M_PI;
            if (dyaw < -M_PI) dyaw += 2 * M_PI;
            sum += yaw_seq[i] + dyaw;
            count++;
        }
        yaw_seq[i] = sum / count;
        // wrap
        if (yaw_seq[i] > M_PI) yaw_seq[i] -= 2 * M_PI;
        if (yaw_seq[i] < -M_PI) yaw_seq[i] += 2 * M_PI;
    }
}

Eigen::VectorXd AckermannPredictor::fitPolynomial8(const std::vector<double>& t_seq, const std::vector<double>& data_seq) {
    int n_points = t_seq.size();
    if (n_points < 9) {
        Eigen::VectorXd poly = Eigen::VectorXd::Zero(9);
        if (n_points > 0) poly(0) = data_seq[0];
        return poly;
    }

    Eigen::MatrixXd A(n_points, 9);
    Eigen::VectorXd b(n_points);

    for (int i = 0; i < n_points; ++i) {
        double t = t_seq[i];
        b(i) = data_seq[i];
        A(i, 0) = 1.0;
        double tt = t;
        for (int j = 1; j < 9; ++j) {
            A(i, j) = tt;
            tt *= t;
        }
    }

    // Normal equations A^T A x = A^T b
    // Using SVD or pseudo-inverse for better numerical stability
    Eigen::VectorXd coeff = A.bdcSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
    return coeff;
}

} // namespace planning
