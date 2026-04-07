# utils.py
# This file loads the MNIST dataset and helps us understand it.
# We keep shared code here so both models can reuse it.

import torch                          # Main PyTorch library
import torchvision                    # Has MNIST dataset built-in
import torchvision.transforms as transforms  # To convert images to tensors
import matplotlib.pyplot as plt       # To display images
import numpy as np                    # For math

# ─────────────────────────────────────────────
# FUNCTION 1: Load the MNIST dataset
# ─────────────────────────────────────────────
def load_mnist(batch_size=64):
    """
    Downloads MNIST and returns train + test data loaders.

    What is MNIST?
    - 70,000 images of handwritten digits (0–9)
    - Each image is 28x28 pixels in grayscale
    - 60,000 for training, 10,000 for testing
    """

    # Transform: Convert raw images (PIL format) to PyTorch tensors
    # and normalize pixel values from [0, 255] → [0.0, 1.0]
    # WHY? Neural networks train better with small values like 0–1
    transform = transforms.Compose([
        transforms.ToTensor(),           # Convert image to tensor
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean & std deviation
    ])

    # Download and load training data
    # WHY root='./data'? Saves dataset in our 'data' folder
    # WHY train=True? We want the 60,000 training images
    train_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=True,
        download=True,          # Auto-download if not present
        transform=transform
    )

    # Download and load test data
    # WHY train=False? We want the 10,000 test images
    test_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # DataLoader wraps the dataset and gives us batches
    # WHY batches? Instead of training on 1 image at a time (slow)
    # or all 60,000 at once (too much memory), we use small batches
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,  # 64 images per batch
        shuffle=True            # Shuffle so model doesn't memorize order
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False           # No need to shuffle test data
    )

    return train_loader, test_loader


# ─────────────────────────────────────────────
# FUNCTION 2: Explore and understand the dataset
# ─────────────────────────────────────────────
def explore_dataset(train_loader):
    """
    Prints shapes and shows sample images.
    WHY? Before building a model, always understand your data!
    """

    # Get one batch of data
    # images shape: (64, 1, 28, 28) → 64 images, 1 color channel, 28x28 pixels
    # labels shape: (64,)           → 64 numbers from 0 to 9
    images, labels = next(iter(train_loader))

    print("=" * 50)
    print("DATASET INFORMATION")
    print("=" * 50)
    print(f"Batch of images shape : {images.shape}")
    print(f"  └─ Meaning          : {images.shape[0]} images, "
          f"{images.shape[1]} channel, "
          f"{images.shape[2]}x{images.shape[3]} pixels")
    print(f"Batch of labels shape : {labels.shape}")
    print(f"Sample labels in batch: {labels[:10].tolist()}")
    print(f"Pixel value range     : [{images.min():.3f}, {images.max():.3f}]")
    print(f"Data type             : {images.dtype}")
    print("=" * 50)

    # Show 10 sample images
    # WHY? Always visually verify your data looks correct
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("Sample MNIST Images", fontsize=14, fontweight='bold')

    for i, ax in enumerate(axes.flat):
        # images[i][0] → get the i-th image, channel 0 (grayscale)
        # .numpy() converts PyTorch tensor to NumPy array for plotting
        ax.imshow(images[i][0].numpy(), cmap='gray')
        ax.set_title(f"Label: {labels[i].item()}", fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("Sample images saved as 'sample_images.png'")


# ─────────────────────────────────────────────
# FUNCTION 3: Evaluate model accuracy
# ─────────────────────────────────────────────
def evaluate(model, test_loader, device):
    """
    Tests how accurate our model is on unseen data.
    WHY? Training accuracy alone doesn't tell us if the model truly learned.
    """

    model.eval()          # Switch to evaluation mode (disables dropout, etc.)
    correct = 0           # Count of correct predictions
    total = 0             # Total images tested

    with torch.no_grad():  # Don't track gradients during testing (saves memory)
        for images, labels in test_loader:
            images = images.to(device)  # Move to GPU if available
            labels = labels.to(device)

            # Flatten images: (batch, 1, 28, 28) → (batch, 784)
            # WHY? Our simple model expects a flat 1D input per image
            images_flat = images.view(images.size(0), -1)

            outputs = model(images_flat)  # Forward pass

            # Get predicted class (index of highest score)
            _, predicted = torch.max(outputs, dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total
    return accuracy


# ─────────────────────────────────────────────
# Run this file directly to explore data
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading MNIST dataset...")
    train_loader, test_loader = load_mnist(batch_size=64)
    print(f"Training batches : {len(train_loader)}")
    print(f"Testing batches  : {len(test_loader)}")
    explore_dataset(train_loader)