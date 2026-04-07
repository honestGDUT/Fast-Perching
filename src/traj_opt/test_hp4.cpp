#include <iostream>
#include "traj_opt/poly_traj_utils.hpp"

int main() {
    CoefficientMat coeffMat;
    coeffMat.setZero();
    // polynomial of order 6. z(t) = 5t^6 - 3t^4 + t^2
    // highest order zCoeff(1) = 5.0 (col 1 is t^6)
    coeffMat(2, 1) = 5.0; 
    coeffMat(2, 3) = -3.0;
    coeffMat(2, 5) = 1.0;

    Piece piece(1.0, coeffMat);
    std::vector<double> durs = {1.0};
    std::vector<CoefficientMat> cMats = {coeffMat};
    Trajectory traj(durs, cMats);
    std::cout << "Highest: " << traj.getHighestPos().transpose() << std::endl;
    return 0;
}
