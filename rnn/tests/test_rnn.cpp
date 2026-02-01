#include <gtest/gtest.h>
#include "rnn.h"

using namespace rnn;

TEST(RNNTest, Initialization) {
    RNN rnn(3, 5, 2);
    EXPECT_EQ(rnn.input_size(), 3);
    EXPECT_EQ(rnn.hidden_size(), 5);
    EXPECT_EQ(rnn.num_layers(), 2);
}

TEST(RNNTest, ForwardPassSequence) {
    RNN rnn(3, 5, 1);

    std::vector<std::vector<double>> sequence = {
        {1.0, 0.5, 0.2},
        {0.8, 0.6, 0.3},
        {0.6, 0.7, 0.4}
    };

    auto outputs = rnn.forward(sequence);

    EXPECT_EQ(outputs.size(), 3);  // 3 timesteps
    for (const auto& output : outputs) {
        EXPECT_EQ(output.size(), 5);  // hidden_size
    }
}

TEST(RNNTest, MultiLayerForward) {
    RNN rnn(3, 5, 2);

    std::vector<std::vector<double>> sequence = {
        {1.0, 0.5, 0.2},
        {0.8, 0.6, 0.3}
    };

    auto outputs = rnn.forward(sequence);

    EXPECT_EQ(outputs.size(), 2);
    EXPECT_EQ(outputs[0].size(), 5);
}

TEST(RNNTest, HiddenStateRange) {
    RNN rnn(3, 5, 1);

    std::vector<std::vector<double>> sequence = {
        {1.0, 0.5, 0.2}
    };

    auto outputs = rnn.forward(sequence);

    // Tanh output should be in [-1, 1]
    for (const auto& output : outputs) {
        for (double val : output) {
            EXPECT_GE(val, -1.0);
            EXPECT_LE(val, 1.0);
        }
    }
}
