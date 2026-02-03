#pragma once

#include "layer_trainable.h"
#include "loss.h"
#include "optimizer.h"
#include "dataset.h"
#include <vector>
#include <memory>

namespace cnn {

/**
 * Neural Network Trainer
 *
 * Puts everything together:
 * - Forward pass
 * - Loss computation
 * - Backward pass
 * - Parameter updates
 *
 * YOU NEED TO IMPLEMENT:
 * - train_epoch(): One complete pass through dataset
 * - evaluate(): Test on validation set
 * - Training loop with metrics
 */
class Trainer {
public:
    /**
     * @param layers Neural network layers
     * @param loss Loss function
     * @param optimizer Optimizer for updates
     */
    Trainer(std::vector<TrainableLayer*> layers,
            Loss* loss,
            Optimizer* optimizer)
        : layers_(layers), loss_(loss), optimizer_(optimizer) {}

    /**
     * Train for one epoch
     * @param train_loader Training data loader
     * @return Average loss over epoch
     *
     * Steps for each batch:
     * 1. Zero gradients
     * 2. Forward pass through all layers
     * 3. Compute loss
     * 4. Backward pass through layers (reverse order!)
     * 5. Update parameters with optimizer
     *
     * Hints:
     * - Loop through all batches
     * - Forward: pass output of layer i to layer i+1
     * - Backward: pass gradient backward through layers
     * - Accumulate loss and count examples
     */
    double train_epoch(DataLoader& train_loader);

    /**
     * Evaluate on dataset (no gradient computation)
     * @param val_loader Validation data loader
     * @return (average_loss, accuracy)
     *
     * Hints:
     * - No backward pass needed
     * - Compute predictions and loss
     * - Count correct predictions for accuracy
     */
    std::pair<double, double> evaluate(DataLoader& val_loader);

    /**
     * Train for multiple epochs
     * @param train_loader Training data
     * @param val_loader Validation data
     * @param num_epochs Number of epochs
     *
     * For each epoch:
     * 1. Train on training set
     * 2. Evaluate on validation set
     * 3. Print metrics
     * 4. Track best model (optional)
     *
     * Hints:
     * - Print: "Epoch 1/10 - Train Loss: 0.532 - Val Loss: 0.421 - Val Acc: 0.875"
     * - Reset data loader each epoch
     */
    void train(DataLoader& train_loader, DataLoader& val_loader, int num_epochs);

    /**
     * Get current learning rate (for debugging)
     */
    double get_learning_rate() const;

private:
    /**
     * Forward pass through all layers
     */
    Tensor forward(const Tensor& input);

    /**
     * Backward pass through all layers
     */
    void backward(const Tensor& grad_loss);

    /**
     * Compute accuracy from predictions and targets
     */
    double compute_accuracy(const Tensor& predictions, const Tensor& targets);

    std::vector<TrainableLayer*> layers_;
    Loss* loss_;
    Optimizer* optimizer_;
};

/**
 * Training metrics tracker
 */
struct TrainingMetrics {
    std::vector<double> train_losses;
    std::vector<double> val_losses;
    std::vector<double> val_accuracies;

    void record(double train_loss, double val_loss, double val_acc) {
        train_losses.push_back(train_loss);
        val_losses.push_back(val_loss);
        val_accuracies.push_back(val_acc);
    }

    void print_epoch(int epoch, int total_epochs) {
        printf("Epoch %d/%d - Train Loss: %.4f - Val Loss: %.4f - Val Acc: %.4f\n",
               epoch, total_epochs,
               train_losses.back(),
               val_losses.back(),
               val_accuracies.back());
    }
};

} // namespace cnn
