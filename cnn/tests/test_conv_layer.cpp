#include <gtest/gtest.h>
#include "conv_layer.h"

using namespace cnn;

TEST(ConvLayerTest, OutputSizeCalculation) {
    // Input: 5x5, Kernel: 3x3, Stride: 1, Padding: 0
    // Output: (5-3+0)/1+1 = 3
    ConvLayer layer(1, 1, 3, 1, 0);
    size_t output_size = layer.output_shape({1, 5, 5})[1];
    EXPECT_EQ(output_size, 3);
}

TEST(ConvLayerTest, OutputSizeWithPadding) {
    // Input: 5x5, Kernel: 3x3, Stride: 1, Padding: 1
    // Output: (5-3+2)/1+1 = 5 (same size)
    ConvLayer layer(1, 1, 3, 1, 1);
    size_t output_size = layer.output_shape({1, 5, 5})[1];
    EXPECT_EQ(output_size, 5);
}

TEST(ConvLayerTest, OutputSizeWithStride) {
    // Input: 6x6, Kernel: 3x3, Stride: 2, Padding: 0
    // Output: (6-3+0)/2+1 = 2
    ConvLayer layer(1, 1, 3, 2, 0);
    size_t output_size = layer.output_shape({1, 6, 6})[1];
    EXPECT_EQ(output_size, 2);
}

TEST(ConvLayerTest, OutputChannels) {
    ConvLayer layer(3, 16, 3, 1, 0);
    auto output_shape = layer.output_shape({3, 28, 28});
    EXPECT_EQ(output_shape[0], 16); // out_channels
}

TEST(ConvLayerTest, ForwardPassShape) {
    ConvLayer layer(1, 8, 3, 1, 0);
    Tensor input(1, 5, 5);
    input.fill(1.0);

    Tensor output = layer.forward(input);

    EXPECT_EQ(output.channels(), 8);
    EXPECT_EQ(output.height(), 3);
    EXPECT_EQ(output.width(), 3);
}

TEST(ConvLayerTest, SimpleConvolution) {
    // 1 input channel, 1 output channel, 2x2 kernel
    ConvLayer layer(1, 1, 2, 1, 0);

    // Create 3x3 input
    Tensor input(1, 3, 3);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            input.at(0, i, j) = i * 3 + j + 1; // 1,2,3,4,5,6,7,8,9
        }
    }

    Tensor output = layer.forward(input);

    // Output should be 2x2
    EXPECT_EQ(output.height(), 2);
    EXPECT_EQ(output.width(), 2);
}
