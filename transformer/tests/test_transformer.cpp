#include <gtest/gtest.h>
#include "transformer.h"

using namespace transformer;

TEST(TransformerTest, Initialization) {
    Transformer model(64, 8, 3, 256);

    EXPECT_EQ(model.num_layers(), 3);
}

TEST(TransformerTest, ForwardPass) {
    Transformer model(64, 8, 2, 256);

    Matrix input(10, 64);  // seq_len=10, d_model=64
    input.random();

    Matrix output = model.forward(input);

    EXPECT_EQ(output.rows(), 10);
    EXPECT_EQ(output.cols(), 64);
}

TEST(TransformerTest, SingleLayer) {
    Transformer model(32, 4, 1, 128);

    Matrix input(5, 32);
    input.random();

    Matrix output = model.forward(input);

    EXPECT_EQ(output.rows(), 5);
    EXPECT_EQ(output.cols(), 32);
}

TEST(TransformerTest, MultipleLayersStack) {
    Transformer model(16, 2, 4, 64);

    Matrix input(3, 16);
    input.random();

    Matrix output = model.forward(input);

    EXPECT_EQ(output.rows(), 3);
    EXPECT_EQ(output.cols(), 16);
}
