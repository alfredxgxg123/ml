#pragma once

#include <vector>
#include <cstddef>

namespace lstm {

// Reusing matrix class (same as RNN)
class Matrix {
public:
    Matrix() = default;
    Matrix(size_t rows, size_t cols);

    double& at(size_t i, size_t j);
    double at(size_t i, size_t j) const;

    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }

    void zeros();
    void random(double min = -0.1, double max = 0.1);

    std::vector<double> multiply_vector(const std::vector<double>& vec) const;

    const std::vector<double>& data() const { return data_; }

private:
    size_t index(size_t i, size_t j) const;

    size_t rows_ = 0;
    size_t cols_ = 0;
    std::vector<double> data_;
};

std::vector<double> add_vectors(const std::vector<double>& a,
                               const std::vector<double>& b);
std::vector<double> sigmoid_vector(const std::vector<double>& v);
std::vector<double> tanh_vector(const std::vector<double>& v);
std::vector<double> hadamard_product(const std::vector<double>& a,
                                    const std::vector<double>& b);

} // namespace lstm
