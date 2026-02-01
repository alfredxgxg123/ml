#include <gtest/gtest.h>
#include "multi_head_attention.h"

using namespace transformer;

TEST(MultiHeadAttentionTest, Initialization) {
    MultiHeadAttention mha(64, 8);

    EXPECT_EQ(mha.d_model(), 64);
    EXPECT_EQ(mha.num_heads(), 8);
    EXPECT_EQ(mha.d_k(), 8);  // 64 / 8
}

TEST(MultiHeadAttentionTest, OutputDimensions) {
    MultiHeadAttention mha(64, 8);

    Matrix Q(10, 64);  // seq_len=10, d_model=64
    Matrix K(10, 64);
    Matrix V(10, 64);

    Q.random();
    K.random();
    V.random();

    Matrix output = mha.forward(Q, K, V);

    EXPECT_EQ(output.rows(), 10);   // seq_len preserved
    EXPECT_EQ(output.cols(), 64);   // d_model preserved
}

TEST(MultiHeadAttentionTest, DifferentSequenceLengths) {
    MultiHeadAttention mha(32, 4);

    Matrix Q(5, 32);
    Matrix K(5, 32);
    Matrix V(5, 32);

    Q.random();
    K.random();
    V.random();

    Matrix output = mha.forward(Q, K, V);

    EXPECT_EQ(output.rows(), 5);
    EXPECT_EQ(output.cols(), 32);
}
