#include "trainer.h"
#include <iostream>
#include <iomanip>

namespace cnn {

double Trainer::train_epoch(DataLoader& train_loader) {
    // TODO: Train for one epoch
    //
    // Steps:
    // 1. Reset data loader
    // 2. For each batch:
    //      a. Zero gradients
    //      b. Forward pass
    //      c. Compute loss
    //      d. Backward pass
    //      e. Update parameters
    //      f. Accumulate loss
    // 3. Return average loss
    //
    // Hints:
    // - Loop: while (train_loader.has_next())
    // - Get batch: auto [data, labels] = train_loader.next_batch();
    // - Forward through layers: output = layers_[0]->forward(data); etc.
    // - Backward in reverse: from last layer to first
    // - optimizer_->step() with all parameters

    return 0.0; // PLACEHOLDER
}

std::pair<double, double> Trainer::evaluate(DataLoader& val_loader) {
    // TODO: Evaluate on validation set
    //
    // Steps:
    // 1. Reset data loader
    // 2. For each batch:
    //      a. Forward pass (no backward!)
    //      b. Compute loss
    //      c. Compute predictions (argmax)
    //      d. Count correct predictions
    //      e. Accumulate loss and accuracy
    // 3. Return (average_loss, accuracy)
    //
    // Hints:
    // - No gradient computation needed
    // - Accuracy = correct_predictions / total_examples
    // - Prediction: argmax of output probabilities

    return {0.0, 0.0}; // PLACEHOLDER
}

void Trainer::train(DataLoader& train_loader, DataLoader& val_loader,
                   int num_epochs) {
    // TODO: Complete training loop
    //
    // For each epoch:
    // 1. Train on training set
    // 2. Evaluate on validation set
    // 3. Print metrics
    // 4. (Optional) Save best model
    //
    // Steps:
    // 1. For epoch in range(num_epochs):
    //      train_loss = train_epoch(train_loader)
    //      val_loss, val_acc = evaluate(val_loader)
    //      Print: "Epoch X/Y - Train Loss: ... Val Loss: ... Val Acc: ..."
    //
    // Hints:
    // - Use printf or std::cout with formatting
    // - Track metrics over epochs
    // - Can add early stopping, learning rate decay, etc.

    // PLACEHOLDER
}

Tensor Trainer::forward(const Tensor& input) {
    // TODO: Forward through all layers
    //
    // Steps:
    // 1. Start with input
    // 2. For each layer:
    //      output = layer->forward(current)
    //      current = output
    // 3. Return final output
    //
    // Hints:
    // - Chain layers: layer1(layer0(input))

    return Tensor(); // PLACEHOLDER
}

void Trainer::backward(const Tensor& grad_loss) {
    // TODO: Backward through all layers
    //
    // Steps:
    // 1. Start with grad_loss (from loss function)
    // 2. For each layer in REVERSE order:
    //      grad = layer->backward(current_grad)
    //      current_grad = grad
    //
    // Hints:
    // - Reverse iteration: for (int i = layers_.size()-1; i >= 0; --i)
    // - TrainableLayer* layer = layers_[i];

    // PLACEHOLDER
}

double Trainer::compute_accuracy(const Tensor& predictions,
                                const Tensor& targets) {
    // TODO: Compute accuracy
    //
    // Steps:
    // 1. For each example in batch:
    //      Find argmax of predictions (predicted class)
    //      Find argmax of targets (true class, from one-hot)
    //      If match, increment correct count
    // 2. Return correct / total
    //
    // Hints:
    // - Use std::max_element to find argmax
    // - Predictions shape: (batch_size, num_classes)

    return 0.0; // PLACEHOLDER
}

double Trainer::get_learning_rate() const {
    // Can add learning rate getter to optimizer if needed
    return 0.0;
}

} // namespace cnn
