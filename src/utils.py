"""
utils.py
========
Small helpers shared across scripts and the notebook: reproducibility,
device selection, metric computation, and plotting.
"""
# Lets us use modern type-hint syntax (e.g. tuple[...]) on older Python versions
# by postponing evaluation of annotations until they're actually needed.
from __future__ import annotations

# Standard-library module for generating pseudo-random numbers.
import random
# Pathlib gives an object-oriented way to handle filesystem paths.
from pathlib import Path

# NumPy: the core library for fast numerical arrays (used here for labels/metrics).
import numpy as np
# PyTorch: the deep-learning framework that builds and runs our model.
import torch


def set_seed(seed: int = 42) -> None:
    """Make a run reproducible across random / numpy / torch."""
    # WHY seed at all: training uses randomness (weight init, data shuffling,
    # augmentation). Fixing the "seed" makes that randomness repeatable, so the
    # same code produces the same results every run -> easier to debug/compare.

    # Seed Python's built-in random module (used by some data pipelines).
    random.seed(seed)
    # Seed NumPy's random generator (shuffling, augmentations, sampling).
    np.random.seed(seed)
    # Seed PyTorch on the CPU (controls weight initialization, dropout, etc.).
    torch.manual_seed(seed)
    # Only seed the GPU generator if a CUDA GPU is actually present.
    if torch.cuda.is_available():
        # Seed ALL CUDA GPUs so multi-GPU runs are reproducible too.
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Pick the best available device (Apple Silicon MPS, CUDA, or CPU)."""
    # WHY device selection: tensors and the model must live on the same hardware.
    # GPUs (CUDA) and Apple's MPS run math in parallel and are far faster than a
    # CPU for deep learning, so we prefer them when available.

    # First choice: an NVIDIA GPU via CUDA (fastest for most training).
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Second choice: Apple Silicon's Metal Performance Shaders (Mac M-series GPU).
    if torch.backends.mps.is_available():
        return torch.device("mps")
    # Fallback: the CPU, which always works but is the slowest option.
    return torch.device("cpu")


# @torch.no_grad() turns OFF gradient tracking for everything in this function.
# During training we need gradients (to learn), but during evaluation we only run
# predictions -> skipping gradients saves memory and runs faster, with no downside.
@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    """Run the model over a loader. Returns (accuracy, y_true, y_pred)."""
    # Switch the model to "evaluation mode": this changes layers like dropout and
    # batch-norm to behave deterministically instead of as they do during training.
    model.eval()
    # Collect the correct labels (y_true) and the model's guesses (y_pred).
    y_true, y_pred = [], []
    # Iterate over batches from the data loader: x = images, y = true labels.
    for x, y in loader:
        # Move the input images onto the chosen device (GPU/MPS/CPU) for compute.
        x = x.to(device)
        # Forward pass: the model outputs "logits" (one raw score per class).
        logits = model(x)
        # Pick the class with the highest score per image (argmax over classes),
        # then move results back to CPU and convert to a NumPy array.
        preds = logits.argmax(dim=1).cpu().numpy()
        # Append this batch's predictions to the running list.
        y_pred.extend(preds.tolist())
        # Append this batch's true labels (y stays on CPU already).
        y_true.extend(y.numpy().tolist())
    # Turn the Python lists into NumPy arrays for fast elementwise comparison.
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    # Accuracy = fraction of predictions that match the truth. (y_true == y_pred)
    # is a boolean array; its mean is the proportion of True values. Guard against
    # an empty loader (avoid dividing by zero) by returning 0.0 in that case.
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    # Hand back the accuracy plus the raw arrays (handy for a confusion matrix).
    return acc, y_true, y_pred


def plot_history(history: dict, ax=None):
    """Plot train/val loss and val accuracy across epochs."""
    # Import matplotlib lazily (only when plotting is needed) to keep imports light.
    import matplotlib.pyplot as plt

    # If the caller didn't pass axes, create a figure with two side-by-side plots.
    if ax is None:
        _, ax = plt.subplots(1, 2, figsize=(10, 4))
    # X-axis values: epoch numbers 1..N, where N is how many epochs we trained.
    epochs = range(1, len(history["train_loss"]) + 1)
    # LEFT plot: training loss per epoch (lower loss = model fits training data).
    ax[0].plot(epochs, history["train_loss"], label="train loss")
    # Overlay validation loss; if it rises while train loss falls -> overfitting.
    ax[0].plot(epochs, history["val_loss"], label="val loss")
    # Label both axes and show the legend so each line is identifiable.
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    # Title for the left subplot.
    ax[0].set_title("Loss")

    # RIGHT plot: validation accuracy per epoch (higher = better generalization).
    ax[1].plot(epochs, history["val_acc"], color="green", label="val acc")
    # Label the right subplot's axes.
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
    # Accuracy is a fraction from 0 to 1, so fix the y-range for a consistent view.
    ax[1].set_ylim(0, 1); ax[1].legend(); ax[1].set_title("Validation accuracy")
    # Return the axes so the caller can further customize or save the figure.
    return ax


def plot_confusion(y_true, y_pred, classes, ax=None):
    """Plot a labeled confusion matrix using scikit-learn."""
    # Lazy imports: matplotlib for drawing, scikit-learn for the matrix math.
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    # WHAT a confusion matrix shows: a grid where cell (row=true, col=predicted)
    # counts how many samples of a true class were predicted as each class. The
    # diagonal = correct predictions; off-diagonal = which classes get confused.
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    # Create a single square axes if the caller didn't supply one.
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    # Draw the matrix as a heatmap: darker blue = larger count in that cell.
    im = ax.imshow(cm, cmap="Blues")
    # Put class names on the x-axis (predicted), rotated so long names fit.
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    # Put class names on the y-axis (true labels).
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    # Axis labels and a title so the plot is self-explanatory.
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix")
    # Loop over every cell to print its numeric count on top of the color.
    for i in range(len(classes)):
        for j in range(len(classes)):
            # Write the count centered in the cell; use white text on dark cells
            # and black text on light cells so the number stays readable.
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    # Return both the axes (for layout) and the raw matrix (for further analysis).
    return ax, cm
