#include <gtest/gtest.h>
#include "tensor.h"

using namespace cnn;

TEST(TensorTest, Create1DTensor) {
    Tensor t(10);
    EXPECT_EQ(t.size(), 10);
    EXPECT_EQ(t.dim_count(), 1);
}

TEST(TensorTest, Create2DTensor) {
    Tensor t(3, 4);
    EXPECT_EQ(t.size(), 12);
    EXPECT_EQ(t.height(), 3);
    EXPECT_EQ(t.width(), 4);
}

TEST(TensorTest, Create3DTensor) {
    Tensor t(2, 3, 4);
    EXPECT_EQ(t.size(), 24);
    EXPECT_EQ(t.channels(), 2);
    EXPECT_EQ(t.height(), 3);
    EXPECT_EQ(t.width(), 4);
}

TEST(TensorTest, Create4DTensor) {
    Tensor t(2, 3, 4, 5);
    EXPECT_EQ(t.size(), 120);
    EXPECT_EQ(t.batch(), 2);
    EXPECT_EQ(t.channels(), 3);
    EXPECT_EQ(t.height(), 4);
    EXPECT_EQ(t.width(), 5);
}

TEST(TensorTest, FillWithValue) {
    Tensor t(2, 3);
    t.fill(5.0);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            EXPECT_EQ(t.at(i, j), 5.0);
        }
    }
}

TEST(TensorTest, FillWithZeros) {
    Tensor t(3, 3);
    t.random();
    t.zeros();
    for (size_t i = 0; i < t.size(); ++i) {
        EXPECT_EQ(t.data()[i], 0.0);
    }
}

TEST(TensorTest, Access1D) {
    Tensor t(5);
    t.fill(0.0);
    t.at(2) = 3.14;
    EXPECT_EQ(t.at(2), 3.14);
}

TEST(TensorTest, Access2D) {
    Tensor t(3, 4);
    t.fill(0.0);
    t.at(1, 2) = 2.71;
    EXPECT_EQ(t.at(1, 2), 2.71);
}

TEST(TensorTest, Access3D) {
    Tensor t(2, 3, 4);
    t.fill(0.0);
    t.at(1, 1, 2) = 1.41;
    EXPECT_EQ(t.at(1, 1, 2), 1.41);
}

TEST(TensorTest, Access4D) {
    Tensor t(2, 2, 3, 4);
    t.fill(0.0);
    t.at(1, 1, 1, 2) = 1.73;
    EXPECT_EQ(t.at(1, 1, 1, 2), 1.73);
}

TEST(TensorTest, RandomFillInRange) {
    Tensor t(100);
    t.random(-1.0, 1.0);

    bool has_positive = false;
    bool has_negative = false;

    for (size_t i = 0; i < t.size(); ++i) {
        EXPECT_GE(t.data()[i], -1.0);
        EXPECT_LE(t.data()[i], 1.0);
        if (t.data()[i] > 0) has_positive = true;
        if (t.data()[i] < 0) has_negative = true;
    }

    EXPECT_TRUE(has_positive);
    EXPECT_TRUE(has_negative);
}
