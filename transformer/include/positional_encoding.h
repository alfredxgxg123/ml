#pragma once

#include "matrix.h"

namespace transformer {

/**
 * Positional Encoding
 *
 * Adds position information to embeddings
 *
 * PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
 * PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
 *
 * YOU NEED TO IMPLEMENT:
 * - encode(): Generate positional encodings
 */
class PositionalEncoding {
public:
    /**
     * Generate positional encodings
     * @param seq_len Sequence length
     * @param d_model Model dimension
     * @return Positional encoding matrix (seq_len x d_model)
     *
     * For each position pos and dimension i:
     *   if i is even: PE[pos][i] = sin(pos / 10000^(i/d_model))
     *   if i is odd:  PE[pos][i] = cos(pos / 10000^((i-1)/d_model))
     */
    static Matrix encode(size_t seq_len, size_t d_model);

    /**
     * Add positional encoding to input
     * @param input Input embeddings (seq_len x d_model)
     * @return Input + positional encoding
     */
    static Matrix add_positional_encoding(const Matrix& input);
};

} // namespace transformer
