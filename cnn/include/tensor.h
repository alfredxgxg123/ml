#pragma once

#include <vector>
#include <cstddef>
#include <initializer_list>

namespace cnn {

/**
 * Simple tensor class for multi-dimensional arrays
 * Supports 1D, 2D, 3D, and 4D tensors
 *
 * YOU NEED TO IMPLEMENT:
 * - Constructor with dimensions
 * - Element access (at, operator())
 * - Tensor operations (fill, reshape)
 * - Mathematical operations
 */
class Tensor {
public:
    // Constructors
    Tensor() = default;

    /**
     * Create 1D tensor
     */
    explicit Tensor(size_t size);

    /**
     * Create 2D tensor (height, width)
     */
    Tensor(size_t height, size_t width);

    /**
     * Create 3D tensor (channels, height, width)
     */
    Tensor(size_t channels, size_t height, size_t width);

    /**
     * Create 4D tensor (batch, channels, height, width)
     */
    Tensor(size_t batch, size_t channels, size_t height, size_t width);

    // Element access
    double& at(size_t i);
    double at(size_t i) const;

    double& at(size_t i, size_t j);
    double at(size_t i, size_t j) const;

    double& at(size_t c, size_t i, size_t j);
    double at(size_t c, size_t i, size_t j) const;

    double& at(size_t b, size_t c, size_t i, size_t j);
    double at(size_t b, size_t c, size_t i, size_t j) const;

    // Utility
    void fill(double value);
    void zeros();
    void ones();
    void random(double min = -1.0, double max = 1.0);

    // Dimensions
    size_t size() const { return data_.size(); }
    size_t dim_count() const { return dims_.size(); }
    const std::vector<size_t>& dims() const { return dims_; }

    size_t batch() const { return dims_.size() == 4 ? dims_[0] : 1; }
    size_t channels() const { return dims_.size() >= 3 ? dims_[dims_.size()-3] : 1; }
    size_t height() const { return dims_.size() >= 2 ? dims_[dims_.size()-2] : 1; }
    size_t width() const { return dims_.size() >= 1 ? dims_[dims_.size()-1] : 1; }

    // Data access
    std::vector<double>& data() { return data_; }
    const std::vector<double>& data() const { return data_; }

private:
    size_t compute_index(size_t i) const;
    size_t compute_index(size_t i, size_t j) const;
    size_t compute_index(size_t c, size_t i, size_t j) const;
    size_t compute_index(size_t b, size_t c, size_t i, size_t j) const;

    std::vector<double> data_;
    std::vector<size_t> dims_;
};

} // namespace cnn
