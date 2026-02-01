#include <gtest/gtest.h>
#include "positional_encoding.h"
#include <cmath>

using namespace transformer;

TEST(PositionalEncodingTest, Dimensions) {
    Matrix pe = PositionalEncoding::encode(10, 64);

    EXPECT_EQ(pe.rows(), 10);   // seq_len
    EXPECT_EQ(pe.cols(), 64);   // d_model
}

TEST(PositionalEncodingTest, FirstPositionZero) {
    Matrix pe = PositionalEncoding::encode(5, 8);

    // At position 0, sin(0) = 0, cos(0) = 1
    EXPECT_NEAR(pe.at(0, 0), 0.0, 0.001);  // sin(0)
    EXPECT_NEAR(pe.at(0, 1), 1.0, 0.001);  // cos(0)
}

TEST(PositionalEncodingTest, ValueRange) {
    Matrix pe = PositionalEncoding::encode(20, 32);

    // All values should be in [-1, 1] (sin/cos range)
    for (size_t i = 0; i < pe.rows(); ++i) {
        for (size_t j = 0; j < pe.cols(); ++j) {
            EXPECT_GE(pe.at(i, j), -1.0);
            EXPECT_LE(pe.at(i, j), 1.0);
        }
    }
}

TEST(PositionalEncodingTest, AddToInput) {
    Matrix input(5, 8);
    input.random();

    Matrix output = PositionalEncoding::add_positional_encoding(input);

    EXPECT_EQ(output.rows(), 5);
    EXPECT_EQ(output.cols(), 8);
}
