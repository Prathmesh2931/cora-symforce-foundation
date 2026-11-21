
#include <Eigen/Core>
#include <iostream>

// TODO:
// Construct B such that:
//
// R * t = B * vec(R)
//
// t = [u, v]
//
// vec(R) = [R00, R10, R01, R11]
//
// B must have dimensions 2 x 4.

Eigen::Matrix<double, 2, 4> translationRotationCoefficient(
    const Eigen::Vector2d& t) {

    Eigen::Matrix<double, 2, 4> B;

    // TODO 1: Extract u and v from t.

    // TODO 2: Derive the coefficients of the
    // first output equation.

    // TODO 3: Derive the coefficients of the
    // second output equation.
    double u,v = t[0][0],t[1][0];
    cout<<u<<' '<<v;

    return B;
}

Eigen::Vector4d packMatrix(const Eigen::Matrix2d& R) {
    Eigen::Vector4d result;
    int index = 0;

    for (int col = 0; col < 2; ++col) {
        for (int row = 0; row < 2; ++row) {
            result(index++) = R(row, col);
        }
    }

    return result;
}

int main() {

    Eigen::Matrix2d R;
    R << 1, 2,
         3, 4;

    Eigen::Vector2d t;
    t << 5, 7;

    Eigen::Matrix<double, 2, 4> B =
        translationRotationCoefficient(t);

    Eigen::Vector2d predicted = B * packMatrix(R);

    Eigen::Vector2d actual = R * t;

    std::cout << "B:\n" << B << "\n\n";
    std::cout << "Predicted:\n" << predicted << "\n\n";
    std::cout << "Actual:\n" << actual << "\n\n";
    std::cout << "Difference: "
              << (predicted - actual).norm() << "\n";

    return 0;
}
