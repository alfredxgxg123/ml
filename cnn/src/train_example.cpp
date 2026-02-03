#include "layer_trainable.h"
#include "loss.h"
#include "optimizer.h"
#include "dataset.h"
#include "trainer.h"
#include <iostream>
#include <memory>

/**
 * Example: Training a neural network on MNIST
 *
 * This demonstrates the complete training pipeline:
 * 1. Load dataset
 * 2. Create model
 * 3. Define loss and optimizer
 * 4. Train for multiple epochs
 * 5. Evaluate performance
 */
int main() {
    std::cout << "Neural Network Training Example\n";
    std::cout << "================================\n\n";

    // Step 1: Load dataset
    std::cout << "Loading MNIST dataset...\n";

    // Option A: Real MNIST (requires data files)
    // auto train_dataset = std::make_unique<cnn::MNISTDataset>();
    // train_dataset->load_from_files("data/train-images-idx3-ubyte",
    //                               "data/train-labels-idx1-ubyte");

    // Option B: Synthetic data for testing
    auto train_dataset = std::make_unique<cnn::SyntheticDataset>(
        1000,  // num_examples
        784,   // input_dim (28x28 flattened)
        10     // num_classes
    );

    auto val_dataset = std::make_unique<cnn::SyntheticDataset>(
        200,   // validation examples
        784,
        10
    );

    // Create data loaders
    cnn::DataLoader train_loader(train_dataset.get(), 32, true);  // batch_size=32, shuffle
    cnn::DataLoader val_loader(val_dataset.get(), 32, false);

    std::cout << "Train examples: " << train_dataset->size() << "\n";
    std::cout << "Val examples: " << val_dataset->size() << "\n\n";

    // Step 2: Create model
    std::cout << "Creating model...\n";

    std::vector<cnn::TrainableLayer*> layers;

    // Simple MLP: 784 -> 128 -> 64 -> 10
    auto layer1 = std::make_unique<cnn::DenseLayerTrainable>(784, 128);
    auto relu1 = std::make_unique<cnn::ReLUTrainable>();
    auto layer2 = std::make_unique<cnn::DenseLayerTrainable>(128, 64);
    auto relu2 = std::make_unique<cnn::ReLUTrainable>();
    auto layer3 = std::make_unique<cnn::DenseLayerTrainable>(64, 10);

    layers.push_back(layer1.get());
    layers.push_back(relu1.get());
    layers.push_back(layer2.get());
    layers.push_back(relu2.get());
    layers.push_back(layer3.get());

    std::cout << "Model architecture:\n";
    std::cout << "  Dense(784 -> 128) -> ReLU\n";
    std::cout << "  Dense(128 -> 64) -> ReLU\n";
    std::cout << "  Dense(64 -> 10)\n\n";

    // Step 3: Create loss and optimizer
    auto loss = std::make_unique<cnn::CrossEntropyLoss>();
    auto optimizer = std::make_unique<cnn::Adam>(
        0.001,  // learning_rate
        0.9,    // beta1
        0.999,  // beta2
        1e-8    // epsilon
    );

    std::cout << "Loss: Cross Entropy\n";
    std::cout << "Optimizer: Adam (lr=0.001)\n\n";

    // Step 4: Create trainer and train
    cnn::Trainer trainer(layers, loss.get(), optimizer.get());

    std::cout << "Training...\n";
    std::cout << "=" << std::string(60, '=') << "\n";

    int num_epochs = 10;
    trainer.train(train_loader, val_loader, num_epochs);

    std::cout << "\nTraining complete!\n\n";

    // Step 5: Final evaluation
    std::cout << "Final evaluation on validation set...\n";
    auto [final_loss, final_acc] = trainer.evaluate(val_loader);
    std::cout << "Final Val Loss: " << final_loss << "\n";
    std::cout << "Final Val Accuracy: " << (final_acc * 100) << "%\n";

    std::cout << "\n";
    std::cout << "Note: Currently all training functions are skeletons.\n";
    std::cout << "Implement the TODOs to see actual training!\n";
    std::cout << "\n";
    std::cout << "Implementation order:\n";
    std::cout << "1. Loss functions (loss.cpp)\n";
    std::cout << "2. Optimizers (optimizer.cpp)\n";
    std::cout << "3. Layer backward passes (layer_trainable.cpp)\n";
    std::cout << "4. Dataset loading (dataset.cpp)\n";
    std::cout << "5. Trainer (trainer.cpp)\n";

    return 0;
}
