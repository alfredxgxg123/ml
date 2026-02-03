#pragma once

#include "tensor.h"
#include <vector>
#include <string>
#include <utility>

namespace cnn {

/**
 * Dataset Interface
 *
 * YOU NEED TO IMPLEMENT:
 * - Data loading from files
 * - Batch creation
 * - Shuffling
 */
class Dataset {
public:
    virtual ~Dataset() = default;

    /**
     * Get single example
     * @param index Example index
     * @return (data, label) pair
     */
    virtual std::pair<Tensor, Tensor> get(size_t index) const = 0;

    /**
     * Get batch of examples
     * @param indices Indices of examples
     * @return (batch_data, batch_labels) pair
     */
    virtual std::pair<Tensor, Tensor> get_batch(const std::vector<size_t>& indices) const = 0;

    /**
     * Get dataset size
     */
    virtual size_t size() const = 0;

    /**
     * Shuffle dataset (for training)
     */
    virtual void shuffle() = 0;
};

/**
 * MNIST Dataset
 *
 * Load MNIST handwritten digits (28x28 grayscale images)
 *
 * YOU NEED TO IMPLEMENT:
 * - load_from_files(): Parse MNIST binary format
 * - get(): Return single image + label
 * - get_batch(): Return batch of images
 * - normalization: pixels from [0, 255] to [0, 1]
 */
class MNISTDataset : public Dataset {
public:
    /**
     * Load MNIST from files
     * @param images_path Path to images file (e.g., train-images-idx3-ubyte)
     * @param labels_path Path to labels file (e.g., train-labels-idx1-ubyte)
     *
     * MNIST format (binary):
     * Images: magic(4 bytes) | count(4) | rows(4) | cols(4) | pixels...
     * Labels: magic(4 bytes) | count(4) | labels...
     *
     * Hints:
     * - Read as binary file
     * - Use fread() or std::ifstream
     * - Big-endian format (need to swap bytes)
     */
    bool load_from_files(const std::string& images_path,
                        const std::string& labels_path);

    /**
     * Get single example
     * @return (image tensor 1x28x28, label one-hot 10)
     */
    std::pair<Tensor, Tensor> get(size_t index) const override;

    /**
     * Get batch
     * @return (batch_images Nx1x28x28, batch_labels Nx10)
     */
    std::pair<Tensor, Tensor> get_batch(const std::vector<size_t>& indices) const override;

    size_t size() const override { return images_.size(); }

    void shuffle() override;

private:
    /**
     * Convert label to one-hot encoding
     * Example: 3 → [0,0,0,1,0,0,0,0,0,0]
     */
    Tensor label_to_one_hot(int label) const;

    /**
     * Normalize pixel values from [0,255] to [0,1]
     */
    Tensor normalize_image(const std::vector<unsigned char>& image) const;

    std::vector<std::vector<unsigned char>> images_;  // Raw pixel data
    std::vector<int> labels_;                          // Labels 0-9
    std::vector<size_t> indices_;                      // For shuffling
};

/**
 * Simple Synthetic Dataset (for testing)
 *
 * Generate random data for quick testing
 */
class SyntheticDataset : public Dataset {
public:
    /**
     * @param num_examples Number of examples
     * @param input_dim Input dimension
     * @param num_classes Number of classes
     */
    SyntheticDataset(size_t num_examples, size_t input_dim, size_t num_classes);

    std::pair<Tensor, Tensor> get(size_t index) const override;

    std::pair<Tensor, Tensor> get_batch(const std::vector<size_t>& indices) const override;

    size_t size() const override { return data_.size(); }

    void shuffle() override;

private:
    std::vector<Tensor> data_;
    std::vector<Tensor> labels_;
    std::vector<size_t> indices_;
};

/**
 * Data Loader - handles batching and shuffling
 *
 * YOU NEED TO IMPLEMENT:
 * - Batch iteration
 * - Shuffling per epoch
 */
class DataLoader {
public:
    DataLoader(Dataset* dataset, size_t batch_size, bool shuffle = true)
        : dataset_(dataset), batch_size_(batch_size), shuffle_(shuffle) {}

    /**
     * Get next batch
     * @return (batch_data, batch_labels) or empty if done
     *
     * Hints:
     * - Track current position
     * - Reset to 0 when epoch ends
     * - Shuffle if needed
     */
    std::pair<Tensor, Tensor> next_batch();

    /**
     * Reset iterator to beginning
     */
    void reset() {
        current_index_ = 0;
        if (shuffle_) {
            dataset_->shuffle();
        }
    }

    /**
     * Check if more batches available
     */
    bool has_next() const {
        return current_index_ < dataset_->size();
    }

    size_t num_batches() const {
        return (dataset_->size() + batch_size_ - 1) / batch_size_;
    }

private:
    Dataset* dataset_;
    size_t batch_size_;
    bool shuffle_;
    size_t current_index_ = 0;
};

} // namespace cnn
