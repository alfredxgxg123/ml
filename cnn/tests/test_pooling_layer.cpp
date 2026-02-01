#include <gtest/gtest.h>
#include "pooling_layer.h"

using namespace cnn;

TEST(PoolingLayerTest, OutputSizeCalculation) {
    // Input: 4x4, Pool: 2x2, Stride: 2
    // Output: (4-2)/2+1 = 2
    PoolingLayer layer(2, 2);
    auto output_shape = layer.output_shape({1, 4, 4});
    EXPECT_EQ(output_shape[1], 2);
    EXPECT_EQ(output_shape[2], 2);
}

TEST(PoolingLayerTest, MaxPoolingForward) {
    PoolingLayer layer(2, 2, PoolingType::MAX);

    // Create 4x4 input with known values
    Tensor input(1, 4, 4);
    input.fill(0.0);
    input.at(0, 0, 0) = 1.0;
    input.at(0, 0, 2) = 2.0;
    input.at(0, 2, 0) = 3.0;
    input.at(0, 2, 2) = 4.0;

    Tensor output = layer.forward(input);

    EXPECT_EQ(output.height(), 2);
    EXPECT_EQ(output.width(), 2);
    EXPECT_EQ(output.at(0, 0, 0), 1.0); // max of top-left quadrant
    EXPECT_EQ(output.at(0, 0, 1), 2.0); // max of top-right quadrant
    EXPECT_EQ(output.at(0, 1, 0), 3.0); // max of bottom-left quadrant
    EXPECT_EQ(output.at(0, 1, 1), 4.0); // max of bottom-right quadrant
}

TEST(PoolingLayerTest, AveragePoolingForward) {
    PoolingLayer layer(2, 2, PoolingType::AVERAGE);

    // Create 2x2 input
    Tensor input(1, 2, 2);
    input.at(0, 0, 0) = 1.0;
    input.at(0, 0, 1) = 2.0;
    input.at(0, 1, 0) = 3.0;
    input.at(0, 1, 1) = 4.0;

    Tensor output = layer.forward(input);

    EXPECT_EQ(output.height(), 1);
    EXPECT_EQ(output.width(), 1);
    EXPECT_DOUBLE_EQ(output.at(0, 0, 0), 2.5); // average of all
}

TEST(PoolingLayerTest, PreservesChannels) {
    PoolingLayer layer(2, 2);

    Tensor input(3, 4, 4);
    input.fill(1.0);

    Tensor output = layer.forward(input);

    EXPECT_EQ(output.channels(), 3);
}
