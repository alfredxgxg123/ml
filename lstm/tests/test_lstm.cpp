#include <gtest/gtest.h>
#include "lstm.h"

using namespace lstm;

TEST(LSTMTest, Initialization) {
    LSTM lstm(3, 5, 2);
    EXPECT_EQ(lstm.input_size(), 3);
    EXPECT_EQ(lstm.hidden_size(), 5);
    EXPECT_EQ(lstm.num_layers(), 2);
}

TEST(LSTMTest, ForwardSequence) {
    LSTM lstm(3, 5, 1);

    std::vector<std::vector<double>> sequence = {
        {1.0, 0.5, 0.2},
        {0.8, 0.6, 0.3},
        {0.6, 0.7, 0.4}
    };

    auto outputs = lstm.forward(sequence);

    EXPECT_EQ(outputs.size(), 3);
    for (const auto& output : outputs) {
        EXPECT_EQ(output.size(), 5);
    }
}

TEST(LSTMTest, MultiLayerForward) {
    LSTM lstm(3, 5, 2);

    std::vector<std::vector<double>> sequence = {
        {1.0, 0.5, 0.2},
        {0.8, 0.6, 0.3}
    };

    auto outputs = lstm.forward(sequence);

    EXPECT_EQ(outputs.size(), 2);
    EXPECT_EQ(outputs[0].size(), 5);
}

TEST(LSTMTest, OutputRange) {
    LSTM lstm(3, 5, 1);

    std::vector<std::vector<double>> sequence = {
        {1.0, 0.5, 0.2}
    };

    auto outputs = lstm.forward(sequence);

    for (const auto& output : outputs) {
        for (double val : output) {
            EXPECT_GE(val, -1.0);
            EXPECT_LE(val, 1.0);
        }
    }
}
