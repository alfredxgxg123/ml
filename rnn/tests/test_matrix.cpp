#include <gtest/gtest.h>
#include "matrix.h"

using namespace rnn;

TEST(MatrixTest, CreateMatrix) {
    Matrix m(3, 4);
    EXPECT_EQ(m.rows(), 3);
    EXPECT_EQ(m.cols(), 4);
    EXPECT_EQ(m.size(), 12);
}

TEST(MatrixTest, AccessElements) {
    Matrix m(2, 3);
    m.zeros();
    m.at(1, 2) = 5.0;
    EXPECT_EQ(m.at(1, 2), 5.0);
}

TEST(MatrixTest, MatrixMultiplication) {
    Matrix a(2, 3);
    Matrix b(3, 2);
    a.ones();
    b.ones();

    Matrix c = a.multiply(b);
    EXPECT_EQ(c.rows(), 2);
    EXPECT_EQ(c.cols(), 2);
    EXPECT_EQ(c.at(0, 0), 3.0);
}

TEST(MatrixTest, MatrixVectorMultiplication) {
    Matrix m(2, 3);
    m.at(0, 0) = 1; m.at(0, 1) = 2; m.at(0, 2) = 3;
    m.at(1, 0) = 4; m.at(1, 1) = 5; m.at(1, 2) = 6;

    std::vector<double> v = {1, 1, 1};
    auto result = m.multiply_vector(v);

    EXPECT_EQ(result.size(), 2);
    EXPECT_EQ(result[0], 6.0);
    EXPECT_EQ(result[1], 15.0);
}

TEST(MatrixTest, Addition) {
    Matrix a(2, 2);
    Matrix b(2, 2);
    a.ones();
    b.ones();

    Matrix c = a.add(b);
    EXPECT_EQ(c.at(0, 0), 2.0);
}

TEST(MatrixTest, TanhActivation) {
    Matrix m(2, 2);
    m.zeros();

    Matrix result = m.tanh();
    EXPECT_NEAR(result.at(0, 0), 0.0, 0.001);
}
