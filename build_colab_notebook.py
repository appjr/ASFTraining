"""Build the SELF-CONTAINED Colab notebook (run: `python build_colab_notebook.py`).

Everything the notebook needs is inlined into its own cells: no `src/` package,
no local files. It downloads EuroSAT itself and uses paths relative to the
working directory (e.g. /content on Colab)."""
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
# Black-and-White Satellite Image Classification (Google Colab)
### Recognizing land cover from **grayscale satellite images** — fully self-contained

This notebook runs **top to bottom with no extra files**. On Google Colab just
choose **Runtime ▸ Run all**. A GPU is optional (Runtime ▸ Change runtime type ▸
GPU) — it also runs fine on CPU in a few minutes.

What it does:
1. **Downloads** real satellite images (EuroSAT — Sentinel-2 patches, no account).
2. **Converts them to black & white** and builds a train / validation split.
3. **Builds and trains** a small Convolutional Neural Network (CNN) in PyTorch.
4. **Evaluates** it (accuracy curves + confusion matrix).
5. **Identifies new, unseen images** — the goal of the exercise.

Unlike radar (SAR) imagery, these grayscale optical images are **recognizable**:
you can see forests, rivers, fields and city blocks by eye.
""")

md(r"""
## 0. Setup

Colab already includes everything below; the `pip install` line is there only if
you run this elsewhere. The next cell imports libraries and picks a device.
""")

code(r"""
# Uncomment if running outside Colab and something is missing:
# !pip -q install torch numpy pillow scikit-learn matplotlib requests

# Standard-library helpers: file paths, downloads to memory, file globbing,
# randomness, file copying/deleting, and reading .zip archives.
import os, io, glob, random, shutil, zipfile
# Path is a convenient, OS-independent way to build and join file paths.
from pathlib import Path

# NumPy: fast numerical arrays (we store images as arrays of numbers).
import numpy as np
# requests: downloads files over the internet (the EuroSAT dataset).
import requests
# Pillow (PIL): opens, converts and resizes image files.
from PIL import Image
# PyTorch: the deep-learning library that powers our neural network.
import torch
# nn holds neural-network building blocks (layers, loss functions).
import torch.nn as nn
# functional has stateless ops like softmax we call directly.
import torch.nn.functional as F
# Dataset/DataLoader feed images to the model in shuffled mini-batches.
from torch.utils.data import Dataset, DataLoader
# Matplotlib: draws the images, training curves and confusion matrix.
import matplotlib.pyplot as plt
# scikit-learn: ready-made evaluation reports and the confusion matrix.
from sklearn.metrics import classification_report, confusion_matrix


# Fixing the random seed makes the run reproducible: same shuffles, same
# weight init, so you get (nearly) the same results every time.
def set_seed(seed=42):
    # Seed Python's, NumPy's and PyTorch's separate random generators.
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    # If a CUDA GPU is present, seed its generator too.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Pick the fastest hardware available to run the network on.
def get_device():
    # NVIDIA GPU (e.g. on Colab) -> use CUDA, the fastest option.
    if torch.cuda.is_available():
        return torch.device("cuda")
    # On Apple Silicon Macs, "mps" is the GPU backend; check it safely.
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    # Fall back to the CPU, which always works (just slower).
    return torch.device("cpu")


# Lock in reproducibility before doing anything random.
set_seed(42)
# Remember the chosen device so we can move data/model onto it later.
DEVICE = get_device()
# Print a quick environment summary so the reader knows what they're on.
print("Device :", DEVICE)
print("PyTorch:", torch.__version__)
""")

md(r"""
## 1. The data: EuroSAT

[EuroSAT](https://github.com/phelber/EuroSAT) is a public benchmark of ~27,000
real **Sentinel-2** satellite patches (64×64), labelled with **10 land-cover
classes**: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial,
Pasture, PermanentCrop, Residential, River, SeaLake.

We convert the colour patches to **black and white (one channel)**. It keeps the
network small and poses a nice question: *how much can you classify from shape &
texture alone, without colour?*
""")

md(r"""
## 2. Download & prepare (grayscale)

The functions below download EuroSAT once (~90 MB from Zenodo) and write a
black-and-white train/val split plus a few held-out `new_samples`:

```
data/train/<class>/*.png
data/val/<class>/*.png
data/new_samples/*.png
```
""")

code(r"""
# Direct download link for the EuroSAT RGB dataset (hosted on Zenodo).
EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
# File extensions we accept as images when scanning folders.
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


# Locate the extracted EuroSAT folder. Different downloads unzip into
# slightly different folder names, so we try a few likely candidates.
def find_source(raw_dir="raw"):
    raw = Path(raw_dir)
    # Check each candidate folder layout in order.
    for cand in (raw / "EuroSAT_RGB", raw / "2750", raw):
        # A valid source is a directory containing class sub-folders, and
        # at least one of those sub-folders must hold image files.
        if cand.is_dir() and any(
            p.is_dir() and any(p.glob(f"*{e}") for e in IMG_EXTS) for p in cand.iterdir()
        ):
            return cand
    # If nothing matched, signal that the dataset still needs downloading.
    raise FileNotFoundError(f"EuroSAT not found under {raw}")


# Download the dataset zip (once) and unpack it into the raw folder.
def download_and_extract(raw_dir="raw"):
    # Make sure the destination folder exists.
    raw = Path(raw_dir); raw.mkdir(parents=True, exist_ok=True)
    # Where the downloaded .zip will be saved.
    zip_path = raw / "EuroSAT_RGB.zip"
    # Skip the download if the zip is already on disk.
    if not zip_path.exists():
        print("Downloading EuroSAT (~90 MB)...")
        # stream=True downloads in chunks so we don't load 90 MB into RAM.
        with requests.get(EUROSAT_URL, stream=True, timeout=600) as r:
            # Raise an error if the server returned a bad status code.
            r.raise_for_status()
            # Open the local file for writing in binary mode.
            with open(zip_path, "wb") as f:
                # Write the file 1 MB (1 << 20 bytes) at a time.
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    print("Extracting...")
    # Open the zip and extract every file into the raw folder.
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw)
    # Return the path to the extracted images for the next step.
    return find_source(raw)


# Open one image, convert it to grayscale, resize it, and save it.
def _save_gray(src_path, dst_path, size):
    # convert("L") collapses 3 colour channels to 1 brightness channel.
    img = Image.open(src_path).convert("L")          # 'L' = grayscale
    # Only resize if the image isn't already the target square size.
    if img.size != (size, size):
        # BILINEAR gives a smooth resize without harsh pixel edges.
        img = img.resize((size, size), Image.BILINEAR)
    # Write the grayscale image out as a PNG.
    img.save(dst_path)


# Build the train / val / new_samples folders from the raw images,
# converting everything to grayscale along the way.
def prepare(src=None, data_root="data", classes=None, per_class=400,
            val_frac=0.2, n_new_per_class=2, size=64, seed=42):
    # Use the given source folder, or auto-detect it if not provided.
    src = Path(src) if src else find_source()
    # A private random generator (seeded) so the split is reproducible.
    data_root = Path(data_root); rng = random.Random(seed)
    # If no class list is given, use every sub-folder name as a class.
    classes = classes or sorted(d.name for d in src.iterdir() if d.is_dir())

    # Delete any previous output so each run starts from a clean slate.
    for split in ("train", "val", "new_samples"):     # start clean
        d = data_root / split
        if d.exists():
            shutil.rmtree(d)

    # Track how many images land in each split per class, for reporting.
    counts = {"train": {}, "val": {}}
    # Process one land-cover class at a time.
    for cls in classes:
        # Collect this class's image files, keeping only real image types.
        files = [p for p in sorted((src / cls).iterdir()) if p.suffix.lower() in IMG_EXTS]
        # Shuffle so the chosen subset isn't biased by file order.
        rng.shuffle(files)
        # Keep only as many files as we need (training set + held-out new).
        files = files[: per_class + n_new_per_class]
        # First few become unseen "new" demo images; the rest are for training.
        new_files, rest = files[:n_new_per_class], files[n_new_per_class:]
        # Reserve a fraction of "rest" for validation (checking progress).
        n_val = int(len(rest) * val_frac)
        # Split the remainder into validation and training files.
        val_files, train_files = rest[:n_val], rest[n_val:]

        # Save the training and validation images into their folders.
        for split, group in (("train", train_files), ("val", val_files)):
            # Create data/<split>/<class>/ to hold this group.
            out = data_root / split / cls; out.mkdir(parents=True, exist_ok=True)
            # Save each image as a zero-padded, grayscale PNG.
            for i, p in enumerate(group):
                _save_gray(p, out / f"{cls}_{i:04d}.png", size)
            # Record how many images this split got for this class.
            counts[split][cls] = len(group)

        # Save the held-out "new" images for the final identify-step demo.
        nd = data_root / "new_samples"; nd.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(new_files):
            # The true class is encoded in the filename so we can grade later.
            _save_gray(p, nd / f"{cls}_{i:02d}__true-{cls}.png", size)
    # Hand back the class list and per-split counts.
    return {"classes": classes, "counts": counts}


# One-call helper: make sure data exists, downloading only if needed.
def ensure(data_root="data", raw_dir="raw", **kw):
    try:
        # First try to reuse an already-extracted dataset.
        src = find_source(raw_dir)
    except FileNotFoundError:
        # Not there yet -> download and unzip it now.
        src = download_and_extract(raw_dir)
    # Then build the grayscale train/val/new_samples folders.
    return prepare(src, data_root, **kw)


# Run the whole data-prep pipeline: 400 images per class, fixed seed.
summary = ensure(per_class=400, seed=42)
# Grab the discovered class names for use throughout the notebook.
CLASSES = summary["classes"]
# Show what we ended up with.
print("classes      :", CLASSES)
print("train counts :", summary["counts"]["train"])
""")

md(r"""
### Look at the data
Always *look* first. These are real satellite views in black & white — see if
**you** can tell the classes apart (forests are dark & textured; water is smooth;
cities are blocky).
""")

code(r"""
# Create a 2-row by 5-column grid of plots (10 cells, one per class).
fig, axes = plt.subplots(2, 5, figsize=(14, 6))
# Pair each grid cell (flattened to a 1D list) with a class name.
for ax, cls in zip(axes.ravel(), CLASSES):
    # Grab the first training PNG for this class.
    path = sorted(glob.glob(f"data/train/{cls}/*.png"))[0]
    # Read and draw it in grayscale (cmap="gray").
    ax.imshow(plt.imread(path), cmap="gray")
    # Label the image with its class and hide the axis ticks.
    ax.set_title(cls, fontsize=10); ax.axis("off")
# Add an overall title above the grid.
fig.suptitle("Black-and-white EuroSAT samples (one per class)")
# Tidy spacing, then display the figure.
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Dataset & data loaders

A `Dataset` loads each PNG as a **1-channel** tensor in `[0,1]`; normalisation
(mean/std) is **measured from the data**. Training uses light, label-preserving
augmentation (flips / 90° rotations); validation does not.
""")

code(r"""
# Fallback normalisation values; real ones get measured from the data below.
IMG_MEAN, IMG_STD = 0.35, 0.20


# Return the class names (sub-folder names) found under a given root folder.
def discover_classes(root):
    root = Path(root)
    return sorted(d.name for d in root.iterdir() if d.is_dir())


# A Dataset tells PyTorch how to fetch one sample (image + label) at a time.
class GrayFolderDataset(Dataset):
    # Loads grayscale PNGs from root/<class>/*.png
    def __init__(self, root, classes, augment=False, mean=IMG_MEAN, std=IMG_STD):
        # Store the folder, class list, augmentation flag and norm stats.
        self.root = Path(root); self.classes = classes
        self.augment = augment; self.mean = mean; self.std = std
        # Map each class name to an integer label (the model needs numbers).
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        # Build a flat list of (image_path, label) pairs to draw from.
        self.samples = []
        for cls in classes:
            # Add every PNG in this class folder with its numeric label.
            for p in sorted((self.root / cls).glob("*.png")):
                self.samples.append((p, self.class_to_idx[cls]))
        # Guard against pointing at an empty/wrong folder.
        if not self.samples:
            raise RuntimeError(f"No images under {self.root}")

    # How many samples the dataset holds (DataLoader needs this).
    def __len__(self):
        return len(self.samples)

    # Fetch and prepare the sample at position idx.
    def __getitem__(self, idx):
        # Look up this sample's file path and label.
        path, label = self.samples[idx]
        # Load as grayscale floats and scale pixel values from 0-255 to 0-1.
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        # Data augmentation: randomly transform training images so the model
        # sees more variety and generalises better (only when augment=True).
        if self.augment:
            # 50% chance: mirror left-right.
            if np.random.rand() < 0.5: arr = np.fliplr(arr).copy()
            # 50% chance: mirror top-bottom.
            if np.random.rand() < 0.5: arr = np.flipud(arr).copy()
            # Rotate by a random multiple of 90 degrees (0, 90, 180 or 270).
            arr = np.rot90(arr, k=np.random.randint(0, 4)).copy()
        # Normalise: subtract the mean and divide by the std so inputs are
        # centred around 0, which helps the network train faster/steadier.
        arr = (arr - self.mean) / self.std
        # Convert to a tensor and add a channel dimension -> shape (1, H, W).
        return torch.from_numpy(arr).unsqueeze(0), label   # (1, H, W)


# Measure the true pixel mean and standard deviation across the training set.
def compute_norm_stats(root, classes):
    # Load images with no normalisation (mean=0, std=1) to read raw values.
    ds = GrayFolderDataset(root, classes, augment=False, mean=0.0, std=1.0)
    # Running totals: sum, sum-of-squares, and pixel count.
    s = ssq = n = 0.0
    for i in range(len(ds)):
        # Get this image's pixel array.
        a = ds[i][0].numpy()
        # Accumulate sum, sum of squares, and number of pixels.
        s += float(a.sum()); ssq += float((a ** 2).sum()); n += a.size
    # Mean is total sum over total pixel count.
    mean = s / n
    # Std from the variance formula E[x^2] - E[x]^2; clamp away from 0.
    return mean, max((ssq / n - mean ** 2) ** 0.5, 1e-3)


# Build the train and validation DataLoaders (batched, optionally shuffled).
def make_dataloaders(data_root, classes, batch_size=64):
    root = Path(data_root)
    # Compute normalisation stats from the training data only.
    mean, std = compute_norm_stats(root / "train", classes)
    # Training dataset: augmentation ON, using measured normalisation.
    train_ds = GrayFolderDataset(root / "train", classes, augment=True, mean=mean, std=std)
    # Validation dataset: augmentation OFF (we want a fair, fixed check).
    val_ds = GrayFolderDataset(root / "val", classes, augment=False, mean=mean, std=std)
    # Shuffle training batches each epoch so the model sees varied order.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    # Keep validation order fixed (no need to shuffle for evaluation).
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


# Create the loaders for our data with batches of 64 images.
train_loader, val_loader = make_dataloaders("data", CLASSES, batch_size=64)
# Pull one batch to inspect its shape (a quick sanity check).
xb, yb = next(iter(train_loader))
# Shape is (batch_size, 1 channel, 64, 64) for grayscale 64x64 images.
print("batch images :", tuple(xb.shape), "  <- (N, channels=1, 64, 64)")
# Show the normalisation values that were measured from the data.
print("auto norm    : mean=%.3f std=%.3f" % (train_loader.dataset.mean, train_loader.dataset.std))
# Report how many images are in each split.
print("train images :", len(train_loader.dataset), "| val images :", len(val_loader.dataset))
""")

md(r"""
## 4. The model — a small CNN

`[Conv→BatchNorm→ReLU→MaxPool] ×3 → AdaptiveAvgPool → Dropout → Linear`.
`in_channels=1` because the images are black & white.
""")

code(r"""
# One reusable CNN stage: learn features, normalise, add non-linearity,
# then halve the image size.
def conv_block(in_ch, out_ch):
    # Sequential chains the layers so they run one after another.
    return nn.Sequential(
        # Conv2d slides learnable 3x3 filters; padding=1 keeps the size.
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        # BatchNorm stabilises/speeds training; ReLU zeroes negatives to add
        # non-linearity; MaxPool2d(2) shrinks height & width by half.
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.MaxPool2d(2))


# Our small Convolutional Neural Network for classifying the patches.
class SatCNN(nn.Module):
    def __init__(self, num_classes, in_channels=1):
        # Required init for any PyTorch module.
        super().__init__()
        # Three conv blocks that progressively extract features and shrink
        # the image while growing the number of channels (16 -> 32 -> 64).
        self.features = nn.Sequential(
            conv_block(in_channels, 16),   # 64 -> 32
            conv_block(16, 32),            # 32 -> 16
            conv_block(32, 64))            # 16 -> 8
        # Average each 64-channel feature map down to a single number.
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Flatten to a vector, drop 30% of units (regularisation), then a
        # Linear layer maps the 64 features to one score per class.
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                        nn.Linear(64, num_classes))

    # Defines how input x flows through the network to produce scores.
    def forward(self, x):
        # features -> global pooling -> classifier, all in one line.
        return self.classifier(self.pool(self.features(x)))


# Build the model for our number of classes and move it onto the device.
model = SatCNN(num_classes=len(CLASSES)).to(DEVICE)
# Print the architecture so you can see all the layers.
print(model)
# Count and print how many learnable numbers (parameters) the model has.
print("\nTrainable parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
""")

md(r"""
## 5. Train

Cross-entropy loss + Adam. Each epoch we train, then measure validation loss &
accuracy, keeping the best weights.
""")

code(r"""
# Decorator: turn off gradient tracking inside this function (faster, less
# memory) because evaluation never updates the model.
@torch.no_grad()
def evaluate(model, loader, device):
    # eval() switches layers like Dropout/BatchNorm to inference behaviour.
    model.eval(); y_true, y_pred = [], []
    # Loop over every batch in the loader.
    for x, y in loader:
        # Run the model; argmax(1) picks the highest-scoring class per image.
        preds = model(x.to(device)).argmax(1).cpu().numpy()
        # Collect predictions and the matching true labels.
        y_pred.extend(preds.tolist()); y_true.extend(y.numpy().tolist())
    # Convert to arrays for easy comparison.
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Accuracy = fraction of predictions that match the truth.
    return float((y_true == y_pred).mean()), y_true, y_pred


# The training loop: improve the model over several passes (epochs).
def train(model, train_loader, val_loader, device, epochs=15, lr=1e-3):
    # Cross-entropy is the standard loss for multi-class classification.
    criterion = nn.CrossEntropyLoss()
    # Adam is a popular optimizer that adapts the learning rate per weight.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # Record metrics each epoch so we can plot them afterwards.
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    # Track the best validation accuracy and the weights that achieved it.
    best_acc, best_state = 0.0, None
    # Repeat the whole dataset "epochs" times.
    for epoch in range(1, epochs + 1):
        # train() enables Dropout/BatchNorm training behaviour.
        model.train(); running = 0.0
        # ---- one training pass over all batches ----
        for x, y in train_loader:
            # Move this batch's images and labels onto the device.
            x, y = x.to(device), y.to(device)
            # Clear gradients left over from the previous step.
            optimizer.zero_grad()
            # Forward pass to get predictions, then compute the loss; backward
            # computes gradients; step() nudges the weights to reduce loss.
            loss = criterion(model(x), y); loss.backward(); optimizer.step()
            # Accumulate loss weighted by batch size for a true average.
            running += loss.item() * x.size(0)
        # Average training loss over all images this epoch.
        train_loss = running / len(train_loader.dataset)

        # ---- validation pass (no weight updates) ----
        model.eval(); vrun = 0.0
        # Disable gradients to save time/memory during validation.
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                # Sum up the validation loss across batches.
                vrun += criterion(model(x), y).item() * x.size(0)
        # Average validation loss this epoch.
        val_loss = vrun / len(val_loader.dataset)
        # Validation accuracy via our helper above.
        val_acc, _, _ = evaluate(model, val_loader, device)

        # Save this epoch's three metrics into the history log.
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss); history["val_acc"].append(val_acc)
        # Print a tidy progress line for this epoch.
        print(f"epoch {epoch:2d}/{epochs} | train_loss {train_loss:.3f} | "
              f"val_loss {val_loss:.3f} | val_acc {val_acc:.3f}")
        # Keep a snapshot of the best-performing weights so far.
        if val_acc >= best_acc:
            best_acc = val_acc
            # Copy weights to CPU so the snapshot is safe to keep around.
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    # Restore the best weights we saw (not necessarily the last epoch's).
    model.load_state_dict(best_state)
    print(f"\nBest validation accuracy: {best_acc:.3f}")
    # Save a checkpoint (weights + classes + normalisation) like a real project.
    Path("models").mkdir(exist_ok=True)
    # Bundle everything needed to reuse the model later into one file.
    torch.save({"state_dict": model.state_dict(), "classes": CLASSES,
                "norm": {"mean": train_loader.dataset.mean,
                         "std": train_loader.dataset.std}}, "models/sat_cnn.pt")
    return history


# Actually train the model for 15 epochs and capture the metric history.
history = train(model, train_loader, val_loader, DEVICE, epochs=15)
""")

code(r"""
# Two side-by-side plots: loss curves on the left, accuracy on the right.
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
# X-axis values: epoch numbers 1..N.
ep = range(1, len(history["train_loss"]) + 1)
# Plot training and validation loss; both should generally trend downward.
ax[0].plot(ep, history["train_loss"], label="train"); ax[0].plot(ep, history["val_loss"], label="val")
# Label the loss plot and show its legend.
ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
# Plot validation accuracy; fix the y-axis to 0..1 for a fair view.
ax[1].plot(ep, history["val_acc"], color="green"); ax[1].set_ylim(0, 1)
# Label the accuracy plot.
ax[1].set_title("Validation accuracy"); ax[1].set_xlabel("epoch")
# Tidy spacing and display.
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. Evaluate — where does it get confused?

The **confusion matrix** shows which classes get mixed up (rows = true, columns =
predicted). Expect sensible confusions: the three vegetation classes, or
River vs Highway. With grayscale + a tiny CNN, ~70–80% across 10 classes is
normal — colour/extra bands recover the rest.
""")

code(r"""
# Run a final evaluation, getting accuracy plus the true and predicted labels.
acc, y_true, y_pred = evaluate(model, val_loader, DEVICE)
# Print the headline accuracy number.
print(f"Validation accuracy: {acc:.3f}\n")
# Per-class precision/recall/F1 report, using readable class names.
print(classification_report(y_true, y_pred, target_names=CLASSES))

# Build the confusion matrix: counts of true class vs predicted class.
cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
# Create a square figure to draw the matrix as a heatmap.
fig, ax = plt.subplots(figsize=(8, 8))
# Show the matrix; darker blue = larger count.
ax.imshow(cm, cmap="Blues")
# Put class names on the x-axis (predicted), rotated so they fit.
ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
# Put class names on the y-axis (true).
ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
# Axis and title labels: rows are true classes, columns are predictions.
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix")
# Write the actual count inside each cell for readability.
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        # Use white text on dark cells, black text on light cells.
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
# Tidy spacing and display.
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Identify NEW images  🛰️

We reload the saved checkpoint (as you would in a real app) and classify the
held-out `new_samples`. The true class is hidden in each filename so we can mark
predictions right/wrong.
""")

code(r"""
# Rebuild a ready-to-use model from a saved checkpoint file.
def load_model(path="models/sat_cnn.pt", device=None):
    # Use the given device, or auto-pick one.
    device = device or get_device()
    # Load the saved dictionary (weights + classes + norm) onto the device.
    ckpt = torch.load(path, map_location=device)
    # Recreate the same architecture sized for the saved class count.
    m = SatCNN(num_classes=len(ckpt["classes"])).to(device)
    # Load the trained weights and switch to evaluation mode.
    m.load_state_dict(ckpt["state_dict"]); m.eval()
    # Attach the saved normalisation stats so predictions match training.
    m.img_mean, m.img_std = ckpt["norm"]["mean"], ckpt["norm"]["std"]
    return m, ckpt["classes"], device


# Predict the class of a single image file.
@torch.no_grad()
def predict_image(model, classes, device, path):
    # Load grayscale and scale pixels to 0-1, just like in training.
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    # Apply the same normalisation the model was trained with.
    arr = (arr - model.img_mean) / model.img_std
    # Add batch and channel dims -> (1, 1, H, W) and move to device.
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    # softmax turns raw scores into probabilities that sum to 1.
    probs = F.softmax(model(x), dim=1).cpu().numpy().ravel()
    # argmax picks the index of the most likely class.
    idx = int(probs.argmax())
    # Return the predicted class name and its confidence (its probability).
    return {"pred": classes[idx], "confidence": float(probs[idx])}


# Load the saved model and gather the held-out "new" images to classify.
m, classes, device = load_model()
paths = sorted(glob.glob("data/new_samples/*.png"))
# Work out a grid size: 5 columns, enough rows to fit every image.
n = len(paths); cols = 5; rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(15, 3.1 * rows))
# Classify and display each new image.
for ax, path in zip(axes.ravel(), paths):
    # Get the model's prediction for this image.
    r = predict_image(m, classes, device, path)
    # Recover the true label, which we hid in the filename earlier.
    true = os.path.basename(path).split("__true-")[-1].replace(".png", "")
    # Mark the prediction OK or wrong (showing the true class if wrong).
    ok = "OK" if true == r["pred"] else f"X (true {true})"
    # Draw the image and hide its axes.
    ax.imshow(plt.imread(path), cmap="gray"); ax.axis("off")
    # Title shows prediction, correctness, and confidence.
    ax.set_title(f"pred: {r['pred']}\n{ok}  (conf {r['confidence']:.2f})", fontsize=8)
# Hide any leftover empty grid cells.
for ax in axes.ravel()[n:]:
    ax.axis("off")
# Overall title, then tidy and display.
fig.suptitle("Classifying new, unseen black-and-white satellite images")
plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Where to go next & recap

* **Use colour / more bands** (`in_channels=3`, load RGB) — biggest accuracy win.
* **More data / longer training** — raise `per_class`, add epochs, or use a
  pretrained ResNet (transfer learning).
* **Fewer classes** — pass `classes=[...]` to `ensure(...)` for a cleaner demo.

**Recap:** we downloaded real satellite images, classified them **in black &
white** with a small CNN, evaluated with a confusion matrix, and identified new
images — all in one self-contained notebook.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
        "colab": {"provenance": []},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path("notebooks/Satellite_Classification_Colab.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("Wrote", out, "with", len(cells), "cells")
