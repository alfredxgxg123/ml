#include "matrix.h"
#include <random>
#include <cmath>
#include <stdexcept>

namespace rnn {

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
    // Hint: Use index(i, j)
    return data_[0]; // PLACEHOLDER
}

double Matrix::at(size_t i, size_t j) const {
    // TODO: Return element at (i, j) (const version)
    return 0.0; // PLACEHOLDER
}

void Matrix::zeros() {
    std::fill(data_.begin(), data_.end(), 0.0);
}

void Matrix::ones() {
    std::fill(data_.begin(), data_.end(), 1.0);
}

void Matrix::random(double min, double max) {
    // TODO: Fill with random values
    // Hint: Use std::random_device, std::mt19937, std::uniform_real_distribution
}

void Matrix::identity() {
    // TODO: Create identity matrix
    // Hint: Set diagonal to 1, rest to 0
}

Matrix Matrix::multiply(const Matrix& other) const {
    // TODO: Matrix multiplication
    // this: (m x n), other: (n x p) -> result: (m x p)
    //
    // For each row i in this:
    //   For each col j in other:
    //     sum = 0
    //     For each k:
    //       sum += this(i,k) * other(k,j)
    //     result(i,j) = sum
    //
    // Hint: Check dimensions match (this->cols == other->rows)

    return Matrix(); // PLACEHOLDER
}

std::vector<double> Matrix::multiply_vector(const std::vector<double>& vec) const {
    // TODO: Matrix-vector multiplication
    // Matrix: (m x n), Vector: (n) -> Result: (m)
    //
    // For each row i:
    //   sum = 0
    //   For each col j:
    //     sum += matrix(i,j) * vec[j]
    //   result[i] = sum
    //
    // Hint: Check dimensions match (cols == vec.size())

    return {}; // PLACEHOLDER
}

Matrix Matrix::add(const Matrix& other) const {
    // TODO: Element-wise addition
    // Hint: Check dimensions match, add corresponding elements

    return Matrix(); // PLACEHOLDER
}

Matrix Matrix::element_wise_multiply(const Matrix& other) const {
    // TODO: Element-wise multiplication (Hadamard product)
    // Hint: Multiply corresponding elements

    return Matrix(); // PLACEHOLDER
}

Matrix Matrix::tanh() const {
    // TODO: Apply tanh to each element
    // Hint: Use std::tanh

    return Matrix(); // PLACEHOLDER
}

Matrix Matrix::sigmoid() const {
    // TODO: Apply sigmoid to each element
    // sigmoid(x) = 1 / (1 + exp(-x))
    // Hint: Use std::exp

    return Matrix(); // PLACEHOLDER
}

size_t Matrix::index(size_t i, size_t j) const {
    // TODO: Convert 2D index to 1D
    // Row-major: index = i * cols + j
    return 0; // PLACEHOLDER
}

std::vector<double> add_vectors(const std::vector<double>& a,
                               const std::vector<double>& b) {
    // TODO: Element-wise vector addition
    // Hint: Check sizes match

    return {}; // PLACEHOLDER
}

std::vector<double> tanh_vector(const std::vector<double>& v) {
    // TODO: Apply tanh to each element
    // Hint: Use std::tanh

    return {}; // PLACEHOLDER
}

} // namespace rnn
