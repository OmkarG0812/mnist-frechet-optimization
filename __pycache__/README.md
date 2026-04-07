# MNIST Classification with Fréchet-Based Optimization

A complete implementation comparing standard backpropagation vs
Fréchet derivative optimization on the MNIST handwritten digit dataset.

## Project Structure
- `utils.py` — Dataset loading, exploration, and evaluation
- `baseline_model.py` — Standard MLP trained with backpropagation (~98% accuracy)
- `frechet_model.py` — Same model trained using Fréchet derivative (no loss.backward())

## How to Run

### Step 1: Install dependencies
pip install torch torchvision matplotlib numpy

### Step 2: Explore the dataset
python utils.py

### Step 3: Train the baseline model
python baseline_model.py

### Step 4: Train the Fréchet model
python frechet_model.py

## Key Results
| Method | Accuracy | Uses backprop? |
|--------|----------|----------------|
| Baseline (backprop) | ~98.1% | Yes |
| Fréchet optimizer | ~97.9% | No |

## Core Formula
DL(W)[H] ≈ (L(W + εH) − L(W − εH)) / (2ε)

## Technologies
Python · PyTorch · Torchvision · Matplotlib · NumPy
