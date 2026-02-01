#include <gtest/gtest.h>
#include "cnn.h"

using namespace cnn;

TEST(CNNTest, AddLayers) {
    CNN network;

    network.add_layer(std::make_unique<ConvLayer>(1, 8, 3));
    network.add_layer(std::make_unique<ActivationLayer>(ActivationType::RELU));

    EXPECT_EQ(network.num_layers(), 2);
}

TEST(CNNTest, ForwardPassThroughLayers) {
    CNN network;

    network.add_layer(std::make_unique<ConvLayer>(1, 4, 3, 1, 0));
    network.add_layer(std::make_unique<ActivationLayer>(ActivationType::RELU));
    network.add_layer(std::make_unique<PoolingLayer>(2, 2));

    Tensor input(1, 6, 6);
    input.fill(1.0);

    Tensor output = network.forward(input);

    // Conv: 6x6 -> 4x4, Pool: 4x4 -> 2x2
    EXPECT_EQ(output.channels(), 4);
    EXPECT_EQ(output.height(), 2);
    EXPECT_EQ(output.width(), 2);
}

TEST(CNNTest, SimpleNetworkArchitecture) {
    CNN network;

    // Simple 2-layer network
    network.add_layer(std::make_unique<ConvLayer>(1, 2, 3));
    network.add_layer(std::make_unique<ActivationLayer>(ActivationType::RELU));

    Tensor input(1, 5, 5);
    input.random();

    Tensor output = network.forward(input);

    EXPECT_EQ(output.channels(), 2);
}
