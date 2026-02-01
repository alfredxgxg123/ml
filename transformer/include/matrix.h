#pragma once

#include <vector>
#include <cstddef>

namespace transformer {

class Matrix {
public:
    Matrix() = default;
    Matrix(size_t rows, size_t cols);
    Matrix(const std::vector<std::vector<double>>& data);

    double& at(size_t i, size_t j);
    double at(size_t i, size_t j) const;

    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }

    void zeros();
    void random(double min = -0.1, double max = 0.1);

    Matrix multiply(const Matrix& other) const;
    Matrix add(const Matrix& other) const;
    Matrix transpose() const;
    Matrix scale(double factor) const;

    // Apply softmax to each row
    Matrix softmax() const;

    const std::vector<double>& data() const { return data_; }

private:
    size_t index(size_t i, size_t j) const;

    size_t rows_ = 0;
    size_t cols_ = 0;
    std::vector<double> data_;
};

// Helper: Layer normalization
Matrix layer_norm(const Matrix& input);

} // namespace transformer
