"""Build the teaching notebook (run once: `python build_notebook.py`)."""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})


md(r"""
# Black-and-White Satellite Image Classification — A Hands-On Workshop
### Teaching a computer to recognize land cover from **grayscale satellite images**

This notebook is a complete, runnable teaching pipeline. By the end you will have:

1. **Downloaded** real satellite images (EuroSAT — Sentinel-2 patches, no account needed).
2. **Converted them to black & white** and organized a train / validation split.
3. **Built and trained** a Convolutional Neural Network (CNN) in PyTorch.
4. **Evaluated** it with accuracy curves and a confusion matrix.
5. **Identified new, unseen images** — the goal of the exercise.

Unlike radar (SAR) imagery, these grayscale optical images are **recognizable**:
you can actually see forests, rivers, fields and city blocks by eye.

> All heavy logic lives in the `src/` package; the notebook imports it and adds
> the narrative. Read those files to see every line of code.
""")

md(r"""
## 0. Setup

Run this once. If something is missing, install the requirements:
`pip install -r requirements.txt`
""")

code(r"""
# 'sys' lets us tweak Python's import path; 'os' handles file paths/folders.
import sys, os
# Our reusable code lives in a sibling 'src/' folder, one level up from notebooks/.
# Adding that parent folder to sys.path lets Python find and import 'src'.
sys.path.append(os.path.abspath(".."))   # make the src/ package importable

# NumPy: fast number/array maths. The workhorse behind most scientific Python.
import numpy as np
# Matplotlib: the plotting library we use to draw images, curves and the matrix.
import matplotlib.pyplot as plt
# PyTorch: the deep-learning framework we use to build and train the CNN.
import torch

# Import small helper functions from our own package (see src/utils.py):
#   set_seed       -> make randomness repeatable (same results every run)
#   get_device     -> pick GPU if available, otherwise CPU
#   evaluate       -> measure accuracy on a dataset
#   plot_history   -> draw the training/validation curves
#   plot_confusion -> draw the confusion matrix
from src.utils import set_seed, get_device, evaluate, plot_history, plot_confusion
# eurosat: downloads and prepares the EuroSAT dataset (see src/eurosat.py).
from src import eurosat
# dataset helpers: list the class names and build PyTorch data loaders.
from src.dataset import discover_classes, make_dataloaders
# build_model: constructs our small CNN architecture (see src/model.py).
from src.model import build_model
# train: the training loop, imported as 'train_mod' to avoid name clashes.
from src import train as train_mod
# predict helpers: load a saved model and classify single images or folders.
from src.predict import load_model, predict_image, predict_path

# Seed all random number generators with 42 so the notebook is reproducible.
set_seed(42)
# Choose where tensors/computation will live (GPU 'cuda'/'mps', or 'cpu').
DEVICE = get_device()
# Print the device and library version so we can confirm the setup worked.
print("Device  :", DEVICE)
print("PyTorch :", torch.__version__)
""")

md(r"""
## 1. The data: EuroSAT

[EuroSAT](https://github.com/phelber/EuroSAT) is a public benchmark of ~27,000
real **Sentinel-2** satellite image patches (64×64 pixels), each labelled with one
of **10 land-cover classes**:

> AnnualCrop · Forest · HerbaceousVegetation · Highway · Industrial · Pasture ·
> PermanentCrop · Residential · River · SeaLake

The original patches are colour (RGB). For this workshop we convert them to
**black and white (grayscale)** — a single channel. Two reasons:

* It keeps the network small and the maths easy to follow (`in_channels=1`).
* It's a great teaching point: **how much can you classify from shape & texture
  alone, without colour?** (Answer: a lot — but colour/extra bands do help, which
  is why we'll see some classes get confused.)
""")

md(r"""
## 2. Download & prepare (grayscale)

`eurosat.ensure(...)` downloads EuroSAT once (~90 MB from Zenodo) and writes a
black-and-white train/val split in the standard *ImageFolder* layout:

```
data/
  train/<class>/*.png
  val/<class>/*.png
  new_samples/*.png      <- held out, used in the inference demo
```

We use a subset per class (`per_class`) to keep training fast; raise it to use
the full dataset.
""")

code(r"""
# Download EuroSAT once and build a grayscale train/val split on disk.
#   data_root -> where the prepared train/ val/ new_samples/ folders go
#   raw_dir   -> where the original downloaded archive is cached
#   per_class -> how many images per class to use (smaller = faster training)
#   seed      -> fixes the random selection so everyone gets the same split
# It returns a summary dict describing what was prepared.
summary = eurosat.ensure(data_root="../data", raw_dir="../raw", per_class=400, seed=42)
# Pull out the list of class names (folder names), e.g. ['AnnualCrop', ...].
CLASSES = summary["classes"]
# Show the classes and how many training images we have for each one.
print("classes      :", CLASSES)
print("train counts :", summary["counts"]["train"])
""")

md(r"""
### Look at the data
A model is only as good as the data you feed it — always *look* first.
These are real satellite views in black & white. See if **you** can tell the
classes apart (forests are dark & textured; water is smooth; cities are blocky).
""")

code(r"""
# 'glob' finds files matching a wildcard pattern (like *.png).
import glob
# Create a grid of 2 rows x 5 columns of plot panels (10 = one per class).
fig, axes = plt.subplots(2, 5, figsize=(14, 6))
# Pair each panel (ax) with one class name; axes.ravel() flattens the grid to 1D.
for ax, cls in zip(axes.ravel(), CLASSES):
    # Find all PNGs for this class, sort them, and take the first one.
    path = sorted(glob.glob(f"../data/train/{cls}/*.png"))[0]
    # Read the image file and draw it in grayscale (cmap='gray').
    ax.imshow(plt.imread(path), cmap="gray")
    # Label the panel with the class name and hide the x/y axis ticks.
    ax.set_title(cls, fontsize=10); ax.axis("off")
# Add one overall title above the whole grid.
fig.suptitle("Black-and-white EuroSAT samples (one per class)")
# Tidy spacing so titles don't overlap, then render the figure.
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Data loaders

`make_dataloaders` wraps the folders in PyTorch `DataLoader`s. Key points
(see `src/dataset.py`):

* Images load as **1-channel** (grayscale) tensors in `[0,1]`.
* Normalisation (mean/std) is **measured from the data automatically**, so the
  same code works for any grayscale dataset.
* The **training** set uses light **augmentation** (flips / 90° rotations), which
  are label-preserving for top-down satellite views and improve generalisation.
* The **validation** set is never augmented — we evaluate on clean data.
""")

code(r"""
# Build two DataLoaders that feed images to the model in batches of 64:
#   train_loader -> shuffled + augmented data used to learn
#   val_loader   -> clean data used only to check progress
train_loader, val_loader = make_dataloaders("../data", CLASSES, batch_size=64)
# Grab one batch to inspect: xb = images, yb = their integer labels.
xb, yb = next(iter(train_loader))
# Show the batch shape: (N images, 1 channel because grayscale, 64x64 pixels).
print("batch images :", tuple(xb.shape), "  <- (N, channels=1, 64, 64)")
# Print the normalisation stats measured automatically from the training images.
print("auto-computed norm: mean=%.3f std=%.3f" % (train_loader.dataset.mean, train_loader.dataset.std))
# Report how many images are in the train and validation sets.
print("train images :", len(train_loader.dataset), " | val images :", len(val_loader.dataset))
""")

md(r"""
## 4. The model — a small CNN

A CNN learns spatial filters that respond to edges, texture and shapes — exactly
what separates a blocky city from a smooth lake. Architecture (`src/model.py`):

```
[Conv 3x3 -> BatchNorm -> ReLU -> MaxPool] x3   (feature extractor)
AdaptiveAvgPool -> Dropout -> Linear(10)        (classifier head)
```

* `in_channels=1` because the images are black & white.
* `BatchNorm` stabilises training; `Dropout` reduces over-fitting.
* `AdaptiveAvgPool` makes it size-agnostic (works for 64×64 or larger tiles).
""")

code(r"""
# Build the CNN: one output neuron per class, placed on our chosen DEVICE.
model = build_model(num_classes=len(CLASSES), device=DEVICE)
# Count total learnable numbers (weights) by summing each parameter's size.
n_params = sum(p.numel() for p in model.parameters())
# Print the layer-by-layer architecture of the model.
print(model)
# Print the parameter count with thousands separators (the ':,' format).
print(f"\nTrainable parameters: {n_params:,}")
""")

md(r"""
## 5. Train

We use **cross-entropy loss** (standard for multi-class classification) and the
**Adam** optimiser. Each epoch we train, then measure loss + accuracy on the
validation set, saving the best checkpoint. The loop lives in `src/train.py`.
""")

code(r"""
# Run the full training loop. This is the slow step (it learns from the data).
#   data_root  -> folder with the prepared train/ and val/ images
#   model_out  -> where to save the best model checkpoint (.pt file)
#   epochs     -> how many full passes over the training data
#   batch_size -> images processed together per step
#   lr         -> learning rate: how big a step the optimiser takes
#   seed       -> reproducible randomness
# Returns the trained model plus 'history' (loss/accuracy recorded each epoch).
model, history = train_mod.train(
    data_root="../data", model_out="../models/sat_cnn.pt",
    epochs=15, batch_size=64, lr=1e-3, seed=42,
)
""")

md(r"""
### Training curves
Loss should fall and validation accuracy should climb. With grayscale + a tiny
CNN, expect roughly **70–80%** across 10 classes — good, given we threw away the
colour/spectral information that production land-cover models rely on.
""")

code(r"""
# Draw the loss and accuracy curves recorded during training.
plot_history(history)
# Tidy the layout and display the plot.
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. Evaluate — where does it get confused?

A single accuracy number hides *which* classes get mixed up. The **confusion
matrix** shows it (rows = true class, columns = predicted). Watch for sensible
confusions: `River` vs `Highway` (both thin lines), or the three vegetation
classes (`AnnualCrop` / `PermanentCrop` / `HerbaceousVegetation`) — hard to tell
apart without colour.
""")

code(r"""
# Run the model over the validation set. Returns overall accuracy plus the
# true labels (y_true) and the model's predictions (y_pred) for every image.
acc, y_true, y_pred = evaluate(model, val_loader, DEVICE)
# Print the single headline accuracy number (fraction correct, 0..1).
print(f"Validation accuracy: {acc:.3f}\n")

# scikit-learn provides a ready-made per-class metrics report.
from sklearn.metrics import classification_report
# Show precision/recall/F1 for each class, using readable class names.
print(classification_report(y_true, y_pred, target_names=CLASSES))

# Make a single square panel to hold the confusion matrix.
fig, ax = plt.subplots(figsize=(8, 8))
# Draw the confusion matrix: rows = true class, columns = predicted class.
plot_confusion(y_true, y_pred, CLASSES, ax=ax)
# Tidy and display.
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Identify NEW images  🛰️

This is the goal: take images the model has **never seen** and classify them.
The `new_samples/` folder holds held-out images (the true class is hidden in the
filename only, so we can check). For each one we show the predicted class and the
**confidence** — the model's probability for its top guess.
""")

code(r"""
# Load the saved checkpoint back into memory. Returns the model, the list of
# class names it was trained on, and the device it lives on.
model_obj, classes, device = load_model("../models/sat_cnn.pt")

# Gather all held-out images the model has never seen, sorted for stable order.
paths = sorted(glob.glob("../data/new_samples/*.png"))
# How many images we need to display.
n = len(paths)
# Lay them out in a grid 5 columns wide; compute rows needed (ceiling division).
cols = 5; rows = (n + cols - 1) // cols
# Create the grid of panels, sized to fit all rows.
fig, axes = plt.subplots(rows, cols, figsize=(15, 3.1 * rows))
# Loop over each panel paired with one image path.
for ax, path in zip(axes.ravel(), paths):
    # Ask the model to classify this image; r holds 'pred' and 'confidence'.
    r = predict_image(model_obj, classes, device, path)
    # The real answer is hidden in the filename after '__true-'; extract it.
    true = os.path.basename(path).split("__true-")[-1].replace(".png", "")
    # Compare prediction to truth to mark it correct ('OK') or wrong ('X').
    ok = "OK" if true == r["pred"] else f"X (true {true})"
    # Show the grayscale image and hide the axes.
    ax.imshow(plt.imread(path), cmap="gray"); ax.axis("off")
    # Title each panel with the prediction, correctness, and confidence score.
    ax.set_title(f"pred: {r['pred']}\n{ok}  (conf {r['confidence']:.2f})", fontsize=8)
# If the grid has leftover empty panels (n not a multiple of 5), hide them.
for ax in axes.ravel()[n:]:
    ax.axis("off")
# Overall title, then tidy and display the figure.
fig.suptitle("Classifying new, unseen black-and-white satellite images")
plt.tight_layout(); plt.show()
""")

code(r"""
# The same thing from the command line (prints predictions + correctness):
# predict_path loads the model, classifies every image in the folder, and
# prints the results. We assign to '_' because we don't need the return value.
_ = predict_path("../data/new_samples", model_path="../models/sat_cnn.pt")
""")

md(r"""
## 8. Where to go next

* **Use colour / more bands.** Grayscale throws away information. EuroSAT also
  ships a 13-band multispectral version; classifying with RGB or all bands
  pushes accuracy past ~95%. Try `in_channels=3` and load RGB.
* **More data / bigger model.** Raise `per_class` toward the full ~2,500/class,
  train longer, or use transfer learning (a pretrained ResNet).
* **Fewer, cleaner classes.** Pass `classes=[...]` to `eurosat.prepare` to focus
  on a handful of visually distinct categories.

## Recap

* We classified **real satellite images in black & white** with a small CNN.
* Single channel (`in_channels=1`) because the images are grayscale.
* We trained, evaluated (curves + confusion matrix), and identified new images.
* The confusion matrix tells the honest story: shape & texture get you most of
  the way; colour/extra bands recover the rest.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path("notebooks/Satellite_Image_Classification.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("Wrote", out, "with", len(cells), "cells")
