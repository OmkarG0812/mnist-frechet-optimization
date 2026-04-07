# baseline_model.py
# ─────────────────────────────────────────────────────────────────────────────
# MNIST Classification using Standard Backpropagation
# This is the "normal" way neural networks are trained.
# ─────────────────────────────────────────────────────────────────────────────

import torch                    # Core PyTorch
import torch.nn as nn           # Neural network building blocks
import torch.optim as optim     # Optimizers (SGD, Adam, etc.)
import matplotlib.pyplot as plt # For plotting training progress
from utils import load_mnist, evaluate   # Our helper functions


# ═════════════════════════════════════════════════════════════════════════════
# STEP 5: BUILD THE MODEL
# ═════════════════════════════════════════════════════════════════════════════
# We'll build a simple 3-layer neural network (also called MLP: Multi-Layer Perceptron)
#
# Architecture:
#   Input:   784 neurons  (28×28 = 784 pixels, flattened)
#   Layer 1: 256 neurons  (learns basic patterns like edges)
#   Layer 2: 128 neurons  (learns combinations of patterns)
#   Output:  10 neurons   (one score per digit class: 0–9)
#
# Think of it like a funnel: 784 → 256 → 128 → 10

class SimpleNet(nn.Module):
    """
    A simple fully-connected neural network for classifying MNIST digits.

    WHY nn.Module?
    Every PyTorch model must inherit from nn.Module.
    It gives us built-in features like parameter tracking, save/load, GPU support.
    """

    def __init__(self):
        super(SimpleNet, self).__init__()  # Always call parent constructor first

        # Define the layers of the network
        # nn.Sequential: Runs layers one after another, in order
        self.network = nn.Sequential(

            # Layer 1: 784 inputs → 256 outputs
            nn.Linear(784, 256),  # Linear transformation: output = weight*input + bias
            nn.ReLU(),            # Activation: makes model learn non-linear patterns
                                  # ReLU: if value < 0, set to 0. Otherwise keep it.
                                  # WHY? Without activation, stacking layers is useless
                                  #      (multiplying matrices is still linear)

            # Layer 2: 256 inputs → 128 outputs
            nn.Linear(256, 128),
            nn.ReLU(),

            # Output layer: 128 inputs → 10 outputs (one per digit class)
            nn.Linear(128, 10)
            # WHY no activation here? CrossEntropyLoss includes Softmax internally.
            # The 10 raw scores are called "logits".
        )

    def forward(self, x):
        """
        Defines how data flows through the network.
        WHY? PyTorch needs to know the computation path for backpropagation.

        x shape: (batch_size, 784)
        output shape: (batch_size, 10)
        """
        return self.network(x)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 6: DEFINE LOSS AND OPTIMIZER
# ═════════════════════════════════════════════════════════════════════════════
def setup_training(model, learning_rate=0.001):
    """
    Sets up the loss function and optimizer.

    LOSS FUNCTION:
    Measures how WRONG the model is.
    Perfect predictions → loss near 0
    Terrible predictions → loss is high
    WHY CrossEntropyLoss? It's designed for multi-class classification.
    It internally applies Softmax and then measures prediction error.

    OPTIMIZER:
    Decides HOW to update weights to reduce the loss.
    Adam is a smart version of gradient descent — it adjusts the learning rate
    automatically for each parameter. Great default choice for beginners.
    """

    # CrossEntropyLoss: Standard loss for classification
    loss_fn = nn.CrossEntropyLoss()

    # Adam optimizer: Updates weights to minimize loss
    # learning_rate=0.001 → How big a step to take when updating weights
    # Too large → overshoots, training unstable
    # Too small → learns too slowly
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    return loss_fn, optimizer


# ═════════════════════════════════════════════════════════════════════════════
# STEP 7: TRAINING LOOP (Standard Backpropagation)
# ═════════════════════════════════════════════════════════════════════════════
def train_baseline(model, train_loader, test_loader, loss_fn, optimizer,
                   device, epochs=10):
    """
    Trains the model using the standard gradient descent + backpropagation.

    TRAINING LOOP — what happens each epoch (one full pass over data):
    1. Get a batch of images and labels
    2. Forward pass: compute predictions
    3. Compute loss: how wrong are we?
    4. Backward pass (backprop): compute how to change each weight
    5. Optimizer step: actually change the weights

    WHY repeat this many times?
    Each pass slightly improves the model. After many passes, it becomes accurate.
    """

    model.train()          # Set model to training mode
    history = {
        'train_loss': [],  # Store loss at each epoch
        'accuracy': []     # Store accuracy at each epoch
    }

    print("=" * 60)
    print("TRAINING BASELINE MODEL (Standard Backpropagation)")
    print("=" * 60)

    for epoch in range(epochs):         # Loop over all epochs
        total_loss = 0.0                # Accumulate loss for this epoch
        num_batches = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            # Move data to GPU if available (for speed), else CPU
            images = images.to(device)
            labels = labels.to(device)

            # ── Flatten images ──────────────────────────────────────────
            # Shape: (64, 1, 28, 28) → (64, 784)
            # WHY? Our nn.Linear layer expects 1D input per sample
            images_flat = images.view(images.size(0), -1)

            # ── Step 1: Zero the gradients ──────────────────────────────
            # WHY? PyTorch ACCUMULATES gradients by default.
            # If we don't clear them, old gradients add to new ones = wrong updates!
            optimizer.zero_grad()

            # ── Step 2: Forward pass ────────────────────────────────────
            # Run input through the model → get 10 scores (logits)
            outputs = model(images_flat)  # shape: (64, 10)

            # ── Step 3: Compute loss ────────────────────────────────────
            # Compare predictions with true labels
            # outputs: (64, 10) logits, labels: (64,) true class indices
            loss = loss_fn(outputs, labels)

            # ── Step 4: Backward pass (THE MAGIC) ──────────────────────
            # Computes gradient of loss with respect to every weight
            # WHY? Gradients tell us: "if I increase this weight slightly,
            #       does the loss go up or down, and by how much?"
            loss.backward()

            # ── Step 5: Update weights ──────────────────────────────────
            # Uses gradients computed above to adjust weights
            # new_weight = old_weight - learning_rate × gradient
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        # ── End of epoch: Report progress ──────────────────────────────
        avg_loss = total_loss / num_batches
        accuracy = evaluate(model, test_loader, device)

        history['train_loss'].append(avg_loss)
        history['accuracy'].append(accuracy)

        print(f"Epoch [{epoch+1:2d}/{epochs}]  "
              f"Loss: {avg_loss:.4f}  "
              f"Test Accuracy: {accuracy:.2f}%")

    print("=" * 60)
    print(f"Training complete! Final accuracy: {history['accuracy'][-1]:.2f}%")
    print("=" * 60)

    return history


# ═════════════════════════════════════════════════════════════════════════════
# STEP 8: PLOT TRAINING RESULTS
# ═════════════════════════════════════════════════════════════════════════════
def plot_training(history, title="Baseline Model Training"):
    """Plots loss and accuracy curves."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # Loss curve
    ax1.plot(history['train_loss'], color='#E74C3C', linewidth=2, marker='o', markersize=4)
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor('#F8F9FA')

    # Accuracy curve
    ax2.plot(history['accuracy'], color='#2ECC71', linewidth=2, marker='s', markersize=4)
    ax2.set_title('Test Accuracy (%)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_ylim([0, 100])
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor('#F8F9FA')

    plt.tight_layout()
    filename = title.lower().replace(" ", "_") + ".png"
    plt.savefig(filename, dpi=100, bbox_inches='tight')
    plt.show()
    print(f"Plot saved as '{filename}'")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 9: MAIN — RUN EVERYTHING
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    # ── Device setup ────────────────────────────────────────────────────────
    # Use GPU if available, else CPU
    # WHY? GPU can process thousands of operations in parallel → much faster training
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ── Load data ───────────────────────────────────────────────────────────
    print("\nLoading MNIST dataset...")
    train_loader, test_loader = load_mnist(batch_size=64)
    print(f"Training batches: {len(train_loader)} | "
          f"Test batches: {len(test_loader)}")

    # ── Build model ─────────────────────────────────────────────────────────
    model = SimpleNet().to(device)  # Move model to GPU/CPU
    print(f"\nModel Architecture:\n{model}")

    # Count parameters (weights) in the model
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal trainable parameters: {total_params:,}")

    # ── Setup training ───────────────────────────────────────────────────────
    loss_fn, optimizer = setup_training(model, learning_rate=0.001)

    # ── Train! ───────────────────────────────────────────────────────────────
    history = train_baseline(
        model, train_loader, test_loader,
        loss_fn, optimizer, device, epochs=10
    )

    # ── Plot results ─────────────────────────────────────────────────────────
    plot_training(history, title="Baseline Model Training")

    # ── Save model ───────────────────────────────────────────────────────────
    # WHY save? So we don't have to retrain from scratch every time
    torch.save(model.state_dict(), 'baseline_model.pth')
    print("\nModel saved as 'baseline_model.pth'")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 9 (EXPLANATION): WHAT DOES loss.backward() ACTUALLY DO?
# ═════════════════════════════════════════════════════════════════════════════
#
# Imagine you're blindfolded on a hilly landscape.
# Your goal: reach the lowest point (minimum loss).
#
# loss.backward() is like feeling the slope under your feet:
# - It calculates the GRADIENT for every weight in the model
# - Gradient = "if I nudge this weight slightly, how much does the loss change?"
# - A positive gradient → weight is making loss go UP → decrease it
# - A negative gradient → weight is making loss go DOWN → increase it
#
# Technically:
# - PyTorch builds a "computation graph" during the forward pass
# - loss.backward() walks this graph in REVERSE using the chain rule
# - It stores gradients in each parameter's .grad attribute
#
# Example:
#   weight.grad = 0.5   → this weight is pushing loss UP
#   new_weight = weight - 0.001 × 0.5 = weight - 0.0005  (slightly reduced)
#
# After optimizer.step() does this for ALL weights, the model improves slightly.
# After thousands of such steps, it becomes accurate!
# ═════════════════════════════════════════════════════════════════════════════