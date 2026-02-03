#include "dataset.h"
#include <fstream>
#include <algorithm>
#include <random>

namespace cnn {

// MNIST Dataset

bool MNISTDataset::load_from_files(const std::string& images_path,
                                   const std::string& labels_path) {
    // TODO: Load MNIST binary files
    //
    // MNIST format:
    // Images file:
    //   [0-3]:   magic number (2051)
    //   [4-7]:   number of images
    //   [8-11]:  rows (28)
    //   [12-15]: cols (28)
    //   [16+]:   pixel data (row-major)
    //
    // Labels file:
    //   [0-3]:   magic number (2049)
    //   [4-7]:   number of labels
    //   [8+]:    labels (0-9)
    //
    // Steps:
    // 1. Open files as binary
    // 2. Read headers (skip magic numbers)
    // 3. Read images (28*28 bytes each)
    // 4. Read labels (1 byte each)
    // 5. Store in images_ and labels_ vectors
    //
    // Hints:
    // - Use std::ifstream with std::ios::binary
    // - Read big-endian integers (need byte swapping on little-endian)
    // - Or use provided sample data for testing first

    return false; // PLACEHOLDER
}

std::pair<Tensor, Tensor> MNISTDataset::get(size_t index) const {
    // TODO: Get single example
    //
    // Steps:
    // 1. Get image from images_[index]
    // 2. Normalize to [0, 1]: divide by 255.0
    // 3. Create Tensor(1, 28, 28) from image
    // 4. Get label from labels_[index]
    // 5. Convert label to one-hot: Tensor(10)
    // 6. Return (image, label) pair
    //
    // Hints:
    // - Use normalize_image() helper
    // - Use label_to_one_hot() helper

    return {}; // PLACEHOLDER
}

std::pair<Tensor, Tensor> MNISTDataset::get_batch(const std::vector<size_t>& indices) const {
    // TODO: Get batch of examples
    //
    // Steps:
    // 1. Create batch tensors:
    //      images: (batch_size, 1, 28, 28)
    //      labels: (batch_size, 10)
    // 2. For each index:
    //      Get example
    //      Copy into batch tensor at position i
    // 3. Return (images, labels)
    //
    // Hints:
    // - Use get() for each index
    // - Stack results into batch tensor

    return {}; // PLACEHOLDER
}

void MNISTDataset::shuffle() {
    // TODO: Shuffle dataset
    //
    // Use indices_ vector to shuffle access order
    // Don't actually move images/labels (expensive)
    //
    // Steps:
    // 1. If indices_ empty, initialize to [0, 1, 2, ..., size-1]
    // 2. Shuffle indices_ using std::shuffle
    //
    // Hints:
    // - std::random_device rd;
    // - std::mt19937 g(rd());
    // - std::shuffle(indices_.begin(), indices_.end(), g);

    // PLACEHOLDER
}

Tensor MNISTDataset::label_to_one_hot(int label) const {
    // TODO: Convert label to one-hot vector
    //
    // Example: 3 → [0,0,0,1,0,0,0,0,0,0]
    //
    // Steps:
    // 1. Create Tensor(10)
    // 2. Fill with zeros
    // 3. Set position [label] to 1.0
    //
    // Hints:
    // - Tensor t(10);
    // - t.zeros();
    // - t.at(label) = 1.0;

    return Tensor(); // PLACEHOLDER
}

Tensor MNISTDataset::normalize_image(const std::vector<unsigned char>& image) const {
    // TODO: Normalize pixel values to [0, 1]
    //
    // Steps:
    // 1. Create Tensor(1, 28, 28)
    // 2. For each pixel:
    //      tensor.at(...) = image[i] / 255.0
    //
    // Hints:
    // - unsigned char is [0, 255]
    // - Divide by 255.0 to get [0.0, 1.0]

    return Tensor(); // PLACEHOLDER
}

// Synthetic Dataset (for quick testing)

SyntheticDataset::SyntheticDataset(size_t num_examples, size_t input_dim,
                                   size_t num_classes) {
    // TODO: Generate random data
    //
    // For testing without real dataset files
    //
    // Steps:
    // 1. For each example:
    //      Create random input tensor (input_dim)
    //      Create random label (0 to num_classes-1)
    //      Convert label to one-hot
    // 2. Store in data_ and labels_
    //
    // Hints:
    // - Use Tensor::random()
    // - Random label: rand() % num_classes

    // PLACEHOLDER
}

std::pair<Tensor, Tensor> SyntheticDataset::get(size_t index) const {
    return {data_[index], labels_[index]};
}

std::pair<Tensor, Tensor> SyntheticDataset::get_batch(
    const std::vector<size_t>& indices) const {
    // TODO: Stack examples into batch
    return {}; // PLACEHOLDER
}

void SyntheticDataset::shuffle() {
    // Similar to MNIST shuffle
}

// Data Loader

std::pair<Tensor, Tensor> DataLoader::next_batch() {
    // TODO: Get next batch from dataset
    //
    // Steps:
    // 1. Check if has_next()
    // 2. Compute batch indices: [current_index, current_index + batch_size)
    // 3. Handle last batch (might be smaller)
    // 4. Get batch from dataset
    // 5. Update current_index
    // 6. Return batch
    //
    // Hints:
    // - Use dataset_->get_batch(indices)
    // - Increment current_index by batch_size
    // - Last batch: min(batch_size, remaining)

    return {}; // PLACEHOLDER
}

} // namespace cnn
