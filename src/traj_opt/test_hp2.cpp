#include <iostream>
#include "traj_opt/poly_traj_utils.hpp"

int main() {
    CoefficientMat coeffMat;
    coeffMat.setZero();
    coeffMat(2, 7) = 5.0; // t^0 

    Piece piece(2.0, coeffMat);
    std::vector<double> durs = {2.0};
    std::vector<CoefficientMat> cMats = {coeffMat};
    Trajectory traj(durs, cMats);
    std::cout << "Highest: " << traj.getHighestPos().transpose() << std::endl;
    return 0;
}
