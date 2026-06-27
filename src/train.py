"""
train.py
========
Train the CNN on the black-and-white satellite dataset (EuroSAT) and save the
weights + class list.

Run from the project root::

    python -m src.train                 # uses defaults
    python -m src.train --epochs 15

It will download + prepare the EuroSAT dataset if `data/train` is missing.
"""
# `from __future__ import annotations` makes all type hints lazy (strings),
# which avoids import-order issues and is harmless at runtime.
from __future__ import annotations

import argparse  # parses command-line flags like --epochs (see main())
import json  # used to save the training history to a .json file
from pathlib import Path  # object-oriented file paths; nicer than raw strings

import torch  # the core PyTorch library (tensors, autograd, optimizers)
import torch.nn as nn  # neural-network building blocks (layers, loss functions)

from . import eurosat  # helper that downloads/prepares the EuroSAT dataset
from .dataset import discover_classes, make_dataloaders  # data loading helpers
from .model import build_model  # builds our CNN model
from .utils import evaluate, get_device, set_seed  # accuracy, device, reproducibility


# The training entry point. Each argument has a sensible default so you can
# call train() with no arguments and still get a working run.
#   epochs      = how many full passes over the training data (see loop below)
#   batch_size  = how many images the model looks at before updating weights
#   lr          = learning rate; how big each weight-update step is
#   seed        = fixes randomness so runs are reproducible
def train(data_root="data", model_out="models/sat_cnn.pt",
          epochs=12, batch_size=32, lr=1e-3, seed=42, quiet=False):
    set_seed(seed)  # seed Python/NumPy/PyTorch RNGs so results are repeatable
    # Pick the best available hardware: GPU (cuda/mps) if present, else CPU.
    device = get_device()

    # Download + prepare the black-and-white EuroSAT dataset on first run.
    # If the data/train folder is missing, fetch and lay out the dataset.
    if not (Path(data_root) / "train").exists():
        if not quiet:
            print("No dataset found -> downloading & preparing EuroSAT (grayscale)...")
        eurosat.ensure(data_root=data_root, seed=seed)

    # Look at the sub-folder names under data/train; each folder is one class
    # (e.g. "Forest", "River"). The folder names become our label set.
    classes = discover_classes(Path(data_root) / "train")
    if not quiet:
        print(f"Classes ({len(classes)}): {classes}")
    # DataLoaders feed images to the model in batches: one for training (the
    # model learns from it) and one for validation (held-out, used only to check).
    train_loader, val_loader = make_dataloaders(data_root, classes, batch_size)
    # Build the CNN with one output per class, and move it onto the device.
    model = build_model(num_classes=len(classes), device=device)

    # The loss function measures how wrong the predictions are. CrossEntropyLoss
    # is the standard choice for multi-class classification: it compares the
    # model's predicted class scores against the true label.
    criterion = nn.CrossEntropyLoss()
    # The optimizer updates the model's weights to reduce the loss. Adam is a
    # popular, robust optimizer that adapts the step size per weight automatically.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Record metrics each epoch so we can plot learning curves later.
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    # Track the best validation accuracy seen so far, for checkpointing.
    best_acc = 0.0

    # One "epoch" is one full pass over the entire training dataset. We repeat
    # for `epochs` passes; the model usually improves a little each time.
    for epoch in range(1, epochs + 1):
        # Put the model in TRAIN mode: layers like Dropout/BatchNorm behave in
        # their training way (e.g. dropout is active, batch stats are updated).
        model.train()
        running = 0.0  # running sum of loss over the epoch (for averaging later)
        # Loop over batches: x = a batch of images, y = their true labels.
        for x, y in train_loader:
            # Move this batch onto the same device as the model (GPU/CPU).
            x, y = x.to(device), y.to(device)
            # Reset gradients to zero. PyTorch accumulates gradients by default,
            # so we must clear last step's gradients before computing new ones.
            optimizer.zero_grad()
            # FORWARD pass: model(x) predicts class scores; criterion compares
            # them to the true labels y and returns a single loss number.
            loss = criterion(model(x), y)
            # BACKWARD pass: compute the gradient of the loss w.r.t. every weight
            # (this is backpropagation / autograd).
            loss.backward()
            # STEP: the optimizer nudges each weight a little to reduce the loss.
            optimizer.step()
            # Accumulate loss weighted by batch size, so the average is exact
            # even if the last batch is smaller than batch_size.
            running += loss.item() * x.size(0)
        # Average training loss for this epoch = total loss / number of images.
        train_loss = running / len(train_loader.dataset)

        # ---- validation ----
        # Validation checks how well the model does on data it did NOT train on.
        # Put the model in EVAL mode so Dropout/BatchNorm behave deterministically.
        model.eval()
        val_running = 0.0  # running sum of validation loss
        # Disable gradient tracking: we're only measuring, not learning, so this
        # saves memory and speeds things up.
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)  # move batch to the device
                # Compute loss on validation images and accumulate it.
                val_running += criterion(model(x), y).item() * x.size(0)
        # Average validation loss for this epoch.
        val_loss = val_running / len(val_loader.dataset)
        # Compute validation accuracy (fraction of images classified correctly).
        val_acc, _, _ = evaluate(model, val_loader, device)

        # Record this epoch's metrics so we can inspect/plot them afterward.
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if not quiet:
            # Print a one-line progress report for this epoch.
            print(f"epoch {epoch:2d}/{epochs} | "
                  f"train_loss {train_loss:.3f} | val_loss {val_loss:.3f} | "
                  f"val_acc {val_acc:.3f}")

        # Save the best model so far (simple checkpointing).
        # "Checkpointing" means saving the model whenever it improves, so if a
        # later epoch gets worse (overfitting), we still keep the best version.
        if val_acc >= best_acc:
            best_acc = val_acc  # remember the new best score
            out = Path(model_out)  # where to write the checkpoint file
            out.parent.mkdir(parents=True, exist_ok=True)  # create folder if needed
            ds = train_loader.dataset  # the dataset, holds normalisation stats
            # Save a dictionary containing everything needed to reuse the model:
            #   state_dict = the learned weights (the actual "brain")
            #   classes    = label names, so predictions map back to class names
            #   norm       = the mean/std used to normalise images at train time;
            #                inference must apply the SAME normalisation to match.
            torch.save({"state_dict": model.state_dict(),
                        "classes": classes,
                        "norm": {"mean": ds.mean, "std": ds.std}}, out)

    if not quiet:
        # Final summary after all epochs are done.
        print(f"\nBest validation accuracy: {best_acc:.3f}")
        print(f"Saved model -> {model_out}")
    # Persist the training curve next to the model (for inspection / notebook).
    hist_path = Path(model_out).parent / "history.json"  # e.g. models/history.json
    hist_path.parent.mkdir(parents=True, exist_ok=True)  # ensure the folder exists
    # Write the metrics history to disk as human-readable JSON.
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    # Return the trained model and its history to whoever called train().
    return model, history


# main() is the command-line wrapper: it reads flags from the terminal and then
# calls train() with those values. This is what runs for `python -m src.train`.
def main():
    # Create a parser that turns command-line text into Python values.
    ap = argparse.ArgumentParser(description="Train a CNN on black-and-white EuroSAT")
    ap.add_argument("--data-root", default="data")  # folder holding the dataset
    ap.add_argument("--model-out", default="models/sat_cnn.pt")  # where to save model
    ap.add_argument("--epochs", type=int, default=12)  # number of full data passes
    ap.add_argument("--batch-size", type=int, default=32)  # images per update step
    ap.add_argument("--lr", type=float, default=1e-3)  # learning rate for Adam
    args = ap.parse_args()  # read the actual values the user passed (or defaults)
    # Hand the parsed options to train() to do the real work.
    train(args.data_root, args.model_out, args.epochs, args.batch_size, args.lr)


# Standard Python idiom: only run main() when this file is executed directly,
# not when it is imported as a module by other code.
if __name__ == "__main__":
    main()
