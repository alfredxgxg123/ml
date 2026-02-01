#include <gtest/gtest.h>
#include "matrix.h"

using namespace transformer;

TEST(MatrixTest, Transpose) {
    Matrix m(2, 3);
    m.at(0, 0) = 1; m.at(0, 1) = 2; m.at(0, 2) = 3;
    m.at(1, 0) = 4; m.at(1, 1) = 5; m.at(1, 2) = 6;

    Matrix t = m.transpose();

    EXPECT_EQ(t.rows(), 3);
    EXPECT_EQ(t.cols(), 2);
    EXPECT_EQ(t.at(0, 0), 1);
    EXPECT_EQ(t.at(1, 0), 2);
    EXPECT_EQ(t.at(2, 1), 6);
}

TEST(MatrixTest, Scale) {
    Matrix m(2, 2);
    m.at(0, 0) = 1; m.at(0, 1) = 2;
    m.at(1, 0) = 3; m.at(1, 1) = 4;

    Matrix s = m.scale(2.0);

    EXPECT_EQ(s.at(0, 0), 2);
    EXPECT_EQ(s.at(1, 1), 8);
}

TEST(MatrixTest, Softmax) {
    Matrix m(2, 3);
    m.at(0, 0) = 1; m.at(0, 1) = 2; m.at(0, 2) = 3;
    m.at(1, 0) = 1; m.at(1, 1) = 1; m.at(1, 2) = 1;

    Matrix s = m.softmax();

    // Each row should sum to 1
    double row0_sum = s.at(0, 0) + s.at(0, 1) + s.at(0, 2);
    double row1_sum = s.at(1, 0) + s.at(1, 1) + s.at(1, 2);

    EXPECT_NEAR(row0_sum, 1.0, 0.001);
    EXPECT_NEAR(row1_sum, 1.0, 0.001);

    // For row 1 (all equal), softmax should be uniform
    EXPECT_NEAR(s.at(1, 0), 1.0/3.0, 0.001);
    EXPECT_NEAR(s.at(1, 1), 1.0/3.0, 0.001);
    EXPECT_NEAR(s.at(1, 2), 1.0/3.0, 0.001);
}
