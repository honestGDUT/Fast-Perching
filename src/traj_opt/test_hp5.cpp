#include <iostream>
#include "traj_opt/poly_traj_utils.hpp"

int main() {
    CoefficientMat coeffMat;
    coeffMat.setZero();
    // z(t) = -t^6 + t^5
    coeffMat(2, 1) = -1.0; 
    coeffMat(2, 2) = 1.0;

    Piece piece(1.0, coeffMat);
    std::vector<double> durs = {1.0};
    std::vector<CoefficientMat> cMats = {coeffMat};
    Trajectory traj(durs, cMats);
    std::cout << "Highest: " << traj.getHighestPos().transpose() << std::endl;
    return 0;
}
