#include "tensor.h"
#include <random>
#include <stdexcept>

namespace cnn {

Tensor::Tensor(size_t size) : dims_({size}) {
    // TODO: Initialize 1D tensor
    // Hint: Resize data_ to size
}

Tensor::Tensor(size_t height, size_t width) : dims_({height, width}) {
    // TODO: Initialize 2D tensor
    // Hint: Resize data_ to height * width
}

Tensor::Tensor(size_t channels, size_t height, size_t width)
    : dims_({channels, height, width}) {
    // TODO: Initialize 3D tensor
    // Hint: Resize data_ to channels * height * width
}

Tensor::Tensor(size_t batch, size_t channels, size_t height, size_t width)
    : dims_({batch, channels, height, width}) {
    // TODO: Initialize 4D tensor
    // Hint: Resize data_ to batch * channels * height * width
}

double& Tensor::at(size_t i) {
    // TODO: Access 1D tensor element
    // Hint: Compute flat index and return data_[index]
    return data_[0]; // PLACEHOLDER
}

double Tensor::at(size_t i) const {
    // TODO: Access 1D tensor element (const version)
    return 0.0; // PLACEHOLDER
}

double& Tensor::at(size_t i, size_t j) {
    // TODO: Access 2D tensor element
    // Hint: Use compute_index(i, j)
    return data_[0]; // PLACEHOLDER
}

double Tensor::at(size_t i, size_t j) const {
    // TODO: Access 2D tensor element (const version)
    return 0.0; // PLACEHOLDER
}

double& Tensor::at(size_t c, size_t i, size_t j) {
    // TODO: Access 3D tensor element
    // Hint: Use compute_index(c, i, j)
    return data_[0]; // PLACEHOLDER
}

double Tensor::at(size_t c, size_t i, size_t j) const {
    // TODO: Access 3D tensor element (const version)
    return 0.0; // PLACEHOLDER
}

double& Tensor::at(size_t b, size_t c, size_t i, size_t j) {
    // TODO: Access 4D tensor element
    // Hint: Use compute_index(b, c, i, j)
    return data_[0]; // PLACEHOLDER
}

double Tensor::at(size_t b, size_t c, size_t i, size_t j) const {
    // TODO: Access 4D tensor element (const version)
    return 0.0; // PLACEHOLDER
}

void Tensor::fill(double value) {
    // TODO: Fill all elements with value
    // Hint: Use std::fill
}

void Tensor::zeros() {
    fill(0.0);
}

void Tensor::ones() {
    fill(1.0);
}

void Tensor::random(double min, double max) {
    // TODO: Fill with random values in [min, max]
    // Hint: Use std::random_device, std::mt19937, std::uniform_real_distribution
}

size_t Tensor::compute_index(size_t i) const {
    // TODO: Compute flat index for 1D access
    // For 1D: index = i
    return 0; // PLACEHOLDER
}

size_t Tensor::compute_index(size_t i, size_t j) const {
    // TODO: Compute flat index for 2D access
    // For 2D (H, W): index = i * W + j
    return 0; // PLACEHOLDER
}

size_t Tensor::compute_index(size_t c, size_t i, size_t j) const {
    // TODO: Compute flat index for 3D access
    // For 3D (C, H, W): index = c * H * W + i * W + j
    return 0; // PLACEHOLDER
}

size_t Tensor::compute_index(size_t b, size_t c, size_t i, size_t j) const {
    // TODO: Compute flat index for 4D access
    // For 4D (B, C, H, W): index = b * C * H * W + c * H * W + i * W + j
    return 0; // PLACEHOLDER
}

} // namespace cnn
