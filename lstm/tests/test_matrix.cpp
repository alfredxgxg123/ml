#include <gtest/gtest.h>
#include "matrix.h"

using namespace lstm;

TEST(MatrixTest, HadamardProduct) {
    std::vector<double> a = {1, 2, 3};
    std::vector<double> b = {4, 5, 6};

    auto result = hadamard_product(a, b);

    EXPECT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], 4);
    EXPECT_EQ(result[1], 10);
    EXPECT_EQ(result[2], 18);
}

TEST(MatrixTest, SigmoidVector) {
    std::vector<double> v = {0.0, 100.0, -100.0};
    auto result = sigmoid_vector(v);

    EXPECT_NEAR(result[0], 0.5, 0.001);
    EXPECT_NEAR(result[1], 1.0, 0.001);
    EXPECT_NEAR(result[2], 0.0, 0.001);
}

TEST(MatrixTest, TanhVector) {
    std::vector<double> v = {0.0, 100.0, -100.0};
    auto result = tanh_vector(v);

    EXPECT_NEAR(result[0], 0.0, 0.001);
    EXPECT_NEAR(result[1], 1.0, 0.001);
    EXPECT_NEAR(result[2], -1.0, 0.001);
}
