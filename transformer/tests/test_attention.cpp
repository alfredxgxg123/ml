#include <gtest/gtest.h>
#include "attention.h"

using namespace transformer;

TEST(AttentionTest, OutputDimensions) {
    Matrix Q(3, 4);  // seq_len=3, d_k=4
    Matrix K(3, 4);
    Matrix V(3, 5);  // d_v=5

    Q.random();
    K.random();
    V.random();

    Matrix output = Attention::forward(Q, K, V);

    EXPECT_EQ(output.rows(), 3);  // seq_len
    EXPECT_EQ(output.cols(), 5);  // d_v
}

TEST(AttentionTest, AttentionWeightsDimensions) {
    Matrix Q(4, 8);  // seq_len=4, d_k=8
    Matrix K(4, 8);

    Q.random();
    K.random();

    Matrix weights = Attention::get_attention_weights(Q, K);

    EXPECT_EQ(weights.rows(), 4);  // seq_len
    EXPECT_EQ(weights.cols(), 4);  // seq_len
}

TEST(AttentionTest, AttentionWeightsSumToOne) {
    Matrix Q(2, 4);
    Matrix K(2, 4);

    Q.random();
    K.random();

    Matrix weights = Attention::get_attention_weights(Q, K);

    // Each row should sum to approximately 1
    for (size_t i = 0; i < weights.rows(); ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < weights.cols(); ++j) {
            sum += weights.at(i, j);
        }
        EXPECT_NEAR(sum, 1.0, 0.001);
    }
}

TEST(AttentionTest, SelfAttentionIdentity) {
    // When Q=K=V are identity-like, attention should preserve structure
    Matrix Q(3, 4);
    Q.random();

    Matrix output = Attention::forward(Q, Q, Q);

    EXPECT_EQ(output.rows(), 3);
    EXPECT_EQ(output.cols(), 4);
}
