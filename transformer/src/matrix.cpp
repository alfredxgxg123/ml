#include "matrix.h"
#include <random>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace transformer {

Matrix::Matrix(size_t rows, size_t cols)
    : rows_(rows), cols_(cols), data_(rows * cols, 0.0) {}

Matrix::Matrix(const std::vector<std::vector<double>>& data)
    : rows_(data.size()), cols_(data.empty() ? 0 : data[0].size()) {
    data_.reserve(rows_ * cols_);
    for (const auto& row : data) {
        data_.insert(data_.end(), row.begin(), row.end());
    }
}

double& Matrix::at(size_t i, size_t j) {
    // TODO: Return element at (i, j)
    return data_[0]; // PLACEHOLDER
}

double Matrix::at(size_t i, size_t j) const {
    // TODO: Return element at (i, j)
    return 0.0; // PLACEHOLDER
}

void Matrix::zeros() {
    std::fill(data_.begin(), data_.end(), 0.0);
}

void Matrix::random(double min, double max) {
    // TODO: Fill with random values
}

Matrix Matrix::multiply(const Matrix& other) const {
    // TODO: Matrix multiplication
    // this: (m x n), other: (n x p) -> result: (m x p)
    return Matrix(); // PLACEHOLDER
}

Matrix Matrix::add(const Matrix& other) const {
    // TODO: Element-wise addition
    return Matrix(); // PLACEHOLDER
}

Matrix Matrix::transpose() const {
    // TODO: Transpose matrix
    // (rows x cols) -> (cols x rows)
    //
    // Hints:
    // - result(j, i) = this(i, j)

    return Matrix(); // PLACEHOLDER
}

Matrix Matrix::scale(double factor) const {
    // TODO: Multiply all elements by factor
    return Matrix(); // PLACEHOLDER
}

Matrix Matrix::softmax() const {
    // TODO: Apply softmax to each row independently
    //
    // For each row:
    // 1. Find max value in row (for numerical stability)
    // 2. Compute exp(x - max) for each element
    // 3. Compute sum of exp values
    // 4. Divide each exp by sum
    //
    // Hints:
    // - Softmax: softmax(x_i) = exp(x_i) / sum(exp(x_j))
    // - Subtract max before exp for numerical stability

    return Matrix(); // PLACEHOLDER
}

size_t Matrix::index(size_t i, size_t j) const {
    // TODO: Row-major indexing
    return 0; // PLACEHOLDER
}

Matrix layer_norm(const Matrix& input) {
    // TODO: Layer normalization
    //
    // For each row (feature vector):
    // 1. Compute mean
    // 2. Compute standard deviation
    // 3. Normalize: (x - mean) / (std + epsilon)
    //
    // Hints:
    // - epsilon = 1e-5 (for numerical stability)
    // - Layer norm normalizes across features (columns)

    return Matrix(); // PLACEHOLDER
}

} // namespace transformer
