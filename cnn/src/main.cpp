#include "cnn.h"
#include <iostream>
#include <iomanip>

int main() {
    std::cout << "CNN Demo - Convolutional Neural Network\n";
    std::cout << "=========================================\n\n";

    // Create a simple CNN for 28x28 grayscale images (like MNIST)
    cnn::CNN network;

    // Architecture:
    // Input: 1x28x28
    // Conv1: 1->8 channels, 3x3 kernel -> 8x26x26
    // ReLU
    // MaxPool: 2x2 -> 8x13x13
    // Conv2: 8->16 channels, 3x3 kernel -> 16x11x11
    // ReLU
    // MaxPool: 2x2 -> 16x5x5 = 400
    // Dense: 400->10 (10 classes)

    network.add_layer(std::make_unique<cnn::ConvLayer>(1, 8, 3));
    network.add_layer(std::make_unique<cnn::ActivationLayer>(cnn::ActivationType::RELU));
    network.add_layer(std::make_unique<cnn::PoolingLayer>(2, 2));

    network.add_layer(std::make_unique<cnn::ConvLayer>(8, 16, 3));
    network.add_layer(std::make_unique<cnn::ActivationLayer>(cnn::ActivationType::RELU));
    network.add_layer(std::make_unique<cnn::PoolingLayer>(2, 2));

    std::cout << "Network architecture created:\n";
    std::cout << "  Conv(1->8, 3x3) -> ReLU -> MaxPool(2x2)\n";
    std::cout << "  Conv(8->16, 3x3) -> ReLU -> MaxPool(2x2)\n";
    std::cout << "  Total layers: " << network.num_layers() << "\n\n";

    // Create dummy input (1 channel, 28x28)
    cnn::Tensor input(1, 28, 28);
    input.random(0.0, 1.0);

    std::cout << "Input shape: " << input.channels() << "x"
              << input.height() << "x" << input.width() << "\n";

    std::cout << "\nNote: Currently all functions are skeletons.\n";
    std::cout << "Implement the TODO sections to see actual forward pass!\n";

    return 0;
}
