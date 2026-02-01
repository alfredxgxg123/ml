#include <gtest/gtest.h>
#include "activation.h"
#include <cmath>

using namespace cnn;

TEST(ActivationTest, ReLUPositive) {
    ActivationLayer relu(ActivationType::RELU);

    Tensor input(3);
    input.at(0) = 1.0;
    input.at(1) = 2.0;
    input.at(2) = 3.0;

    Tensor output = relu.forward(input);

    EXPECT_EQ(output.at(0), 1.0);
    EXPECT_EQ(output.at(1), 2.0);
    EXPECT_EQ(output.at(2), 3.0);
}

TEST(ActivationTest, ReLUNegative) {
    ActivationLayer relu(ActivationType::RELU);

    Tensor input(3);
    input.at(0) = -1.0;
    input.at(1) = -2.0;
    input.at(2) = 0.0;

    Tensor output = relu.forward(input);

    EXPECT_EQ(output.at(0), 0.0);
    EXPECT_EQ(output.at(1), 0.0);
    EXPECT_EQ(output.at(2), 0.0);
}

TEST(ActivationTest, SigmoidZero) {
    ActivationLayer sigmoid(ActivationType::SIGMOID);

    Tensor input(1);
    input.at(0) = 0.0;

    Tensor output = sigmoid.forward(input);

    EXPECT_NEAR(output.at(0), 0.5, 0.001);
}

TEST(ActivationTest, SigmoidRange) {
    ActivationLayer sigmoid(ActivationType::SIGMOID);

    Tensor input(3);
    input.at(0) = -100.0;
    input.at(1) = 0.0;
    input.at(2) = 100.0;

    Tensor output = sigmoid.forward(input);

    EXPECT_NEAR(output.at(0), 0.0, 0.001); // sigmoid(-inf) -> 0
    EXPECT_NEAR(output.at(1), 0.5, 0.001); // sigmoid(0) -> 0.5
    EXPECT_NEAR(output.at(2), 1.0, 0.001); // sigmoid(+inf) -> 1
}

TEST(ActivationTest, TanhZero) {
    ActivationLayer tanh_layer(ActivationType::TANH);

    Tensor input(1);
    input.at(0) = 0.0;

    Tensor output = tanh_layer.forward(input);

    EXPECT_NEAR(output.at(0), 0.0, 0.001);
}

TEST(ActivationTest, TanhRange) {
    ActivationLayer tanh_layer(ActivationType::TANH);

    Tensor input(3);
    input.at(0) = -100.0;
    input.at(1) = 0.0;
    input.at(2) = 100.0;

    Tensor output = tanh_layer.forward(input);

    EXPECT_NEAR(output.at(0), -1.0, 0.001);
    EXPECT_NEAR(output.at(1), 0.0, 0.001);
    EXPECT_NEAR(output.at(2), 1.0, 0.001);
}

TEST(ActivationTest, PreservesShape) {
    ActivationLayer relu(ActivationType::RELU);

    Tensor input(2, 3, 4);
    input.random();

    Tensor output = relu.forward(input);

    EXPECT_EQ(output.channels(), 2);
    EXPECT_EQ(output.height(), 3);
    EXPECT_EQ(output.width(), 4);
}
