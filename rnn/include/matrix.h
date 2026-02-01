#pragma once

#include <vector>
#include <cstddef>

namespace rnn {

/**
 * Simple matrix class for RNN computations
 *
 * YOU NEED TO IMPLEMENT:
 * - Matrix multiplication
 * - Matrix-vector multiplication
 * - Element-wise operations
 * - Activation functions
 */
class Matrix {
public:
    Matrix() = default;
    Matrix(size_t rows, size_t cols);
    Matrix(const std::vector<std::vector<double>>& data);

    // Access
    double& at(size_t i, size_t j);
    double at(size_t i, size_t j) const;

    // Dimensions
    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }
    size_t size() const { return data_.size(); }

    // Initialization
    void zeros();
    void ones();
    void random(double min = -0.1, double max = 0.1);
    void identity();

    // Operations
    Matrix multiply(const Matrix& other) const;
    std::vector<double> multiply_vector(const std::vector<double>& vec) const;
    Matrix add(const Matrix& other) const;
    Matrix element_wise_multiply(const Matrix& other) const;

    // Activation functions
    Matrix tanh() const;
    Matrix sigmoid() const;

    // Data access
    const std::vector<double>& data() const { return data_; }
    std::vector<double>& data() { return data_; }

private:
    size_t index(size_t i, size_t j) const;

    size_t rows_ = 0;
    size_t cols_ = 0;
    std::vector<double> data_;
};

// Helper functions
std::vector<double> add_vectors(const std::vector<double>& a,
                               const std::vector<double>& b);
std::vector<double> tanh_vector(const std::vector<double>& v);

} // namespace rnn
