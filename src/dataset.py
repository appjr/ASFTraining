"""
dataset.py
==========
Turn the folder-of-PNGs on disk into PyTorch `Dataset` / `DataLoader` objects.

We keep this deliberately small and dependency-light (PIL + torch only, no
torchvision) so students can read every line. The folder layout it expects is
the standard "ImageFolder" convention produced by src/eurosat.py::

    root/<class_name>/<image>.png

Each image is loaded as a single-channel (grayscale / black & white) float
tensor in [0, 1] and standardised. We classify the images in black and white, so
a single channel is all the network needs.
"""
# Lets us use newer type-hint syntax (e.g. "str | Path") on older Python too.
from __future__ import annotations

# Path is an object-oriented way to handle file/folder locations across OSes.
from pathlib import Path

# NumPy: fast numerical arrays. We load each image into a NumPy array first.
import numpy as np
# PyTorch: the deep-learning framework that holds our tensors and trains models.
import torch
# PIL (Pillow) opens image files (PNG/JPG) and lets us convert/resize them.
from PIL import Image
# Dataset = "how to fetch one sample". DataLoader = "batch + shuffle many samples".
from torch.utils.data import DataLoader, Dataset

# Fallback normalisation constants (mean/std in [0,1]). These are only used if
# auto-computed stats are unavailable. Standardising inputs helps the network
# train faster and more stably. make_dataloaders() measures the real stats from
# the data, so any grayscale dataset works without touching these.
# IMG_MEAN: the "average brightness" we subtract so inputs are centred near 0.
IMG_MEAN = 0.35
# IMG_STD: the "spread" we divide by so inputs have a consistent scale (~unit std).
IMG_STD = 0.20


def discover_classes(root: str | Path) -> list[str]:
    """Return the sorted class names = sub-folder names under `root`."""
    # Accept either a plain string or a Path; normalise to a Path object.
    root = Path(root)
    # Each sub-folder name IS a class label. We sort so the label order is stable
    # (the same folder always maps to the same integer index across runs).
    return sorted(d.name for d in root.iterdir() if d.is_dir())


# A custom Dataset: subclassing torch's Dataset means we only need to define
# __len__ (how many samples) and __getitem__ (how to get one). PyTorch's
# DataLoader then knows how to iterate and batch our data automatically.
class GrayFolderDataset(Dataset):
    """Loads grayscale (black & white) PNGs from `root/<class>/*.png`."""

    # __init__ runs once when the dataset is created: it indexes the files and
    # stores settings. It does NOT load image pixels yet (that happens lazily).
    def __init__(self, root: str | Path, classes: list[str], augment: bool = False,
                 mean: float = IMG_MEAN, std: float = IMG_STD):
        # Where the class sub-folders live, as a Path object.
        self.root = Path(root)
        # The list of class names; its order defines each class's integer index.
        self.classes = classes
        # Map a class name -> its integer label, e.g. {"forest": 0, "river": 1}.
        # Networks predict numbers, not strings, so we need this lookup.
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        # Whether to apply random data augmentation (on for training, off for val).
        self.augment = augment
        # The mean/std used to standardise pixels (centre and rescale them).
        self.mean = mean
        self.std = std

        # Build the full list of (image_path, label) pairs we can serve.
        self.samples: list[tuple[Path, int]] = []
        # Walk every class folder...
        for cls in classes:
            # ...and find each PNG inside it (sorted for reproducible ordering).
            for p in sorted((self.root / cls).glob("*.png")):
                # Record the file path together with its numeric label.
                self.samples.append((p, self.class_to_idx[cls]))
        # If we found nothing, fail loudly: the data probably wasn't generated.
        if not self.samples:
            raise RuntimeError(f"No images found under {self.root}. "
                               "Did you run the data generator first?")

    # __len__ tells PyTorch how many samples exist (used to size each epoch).
    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, path: Path) -> np.ndarray:
        """Read a PNG as a float32 array in [0,1], shape (H, W)."""
        # Open the file and force it to single-channel grayscale. We only need
        # brightness here, so 1 channel keeps the network small and simple.
        img = Image.open(path).convert("L")          # 'L' = 8-bit grayscale
        # Convert to a float array and scale 0-255 down to 0.0-1.0. Neural nets
        # train better on small, consistent input ranges than on raw 0-255 ints.
        return np.asarray(img, dtype=np.float32) / 255.0

    # __getitem__ returns ONE ready-to-use (tensor, label) sample for index idx.
    # The DataLoader calls this repeatedly to assemble a batch.
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        # Look up which file and label this index refers to.
        path, label = self.samples[idx]
        # Load the actual pixels now (lazy loading saves memory).
        arr = self._load(path)

        if self.augment:
            # Cheap, label-preserving augmentations -> better generalisation.
            # By randomly transforming images, the network sees more variety and
            # is less likely to memorise the training set (overfitting).
            # 50% of the time, mirror the image left<->right.
            if np.random.rand() < 0.5:
                arr = np.fliplr(arr).copy()
            # 50% of the time, mirror the image top<->bottom.
            if np.random.rand() < 0.5:
                arr = np.flipud(arr).copy()
            # Rotate by a random multiple of 90 degrees (0, 90, 180, or 270).
            # For aerial imagery, orientation doesn't change the class label.
            arr = np.rot90(arr, k=np.random.randint(0, 4)).copy()

        # Standardise and add the channel dimension -> (1, H, W).
        # Subtract mean and divide by std so inputs are centred and unit-scaled.
        arr = (arr - self.mean) / self.std
        # NumPy array -> torch tensor; unsqueeze(0) adds the channel axis that
        # convolutional layers expect, giving shape (channels=1, height, width).
        tensor = torch.from_numpy(arr).unsqueeze(0)
        # Return the image tensor and its integer label as a pair.
        return tensor, label


def compute_norm_stats(root: str | Path, classes: list[str]) -> tuple[float, float]:
    """Compute the pixel mean/std (in [0,1]) over a folder of grayscale PNGs.

    Different datasets have different brightness statistics, so we measure them
    from the actual training data instead of hard-coding. The resulting
    (mean, std) are stored in the model checkpoint so inference uses the exact
    same standardisation.
    """
    # Build a dataset with NO standardisation (mean=0, std=1) and no augmentation,
    # so we read the true raw pixel values straight from disk.
    ds = GrayFolderDataset(root, classes, augment=False, mean=0.0, std=1.0)
    # Running totals: s = sum of pixels, ssq = sum of squared pixels, n = count.
    s = ssq = n = 0.0
    # Loop over every image to accumulate statistics.
    for i in range(len(ds)):
        a = ds[i][0].numpy()          # raw values in [0,1] (mean=0, std=1)
        # Add this image's pixel sum, squared sum, and pixel count to the totals.
        s += float(a.sum()); ssq += float((a ** 2).sum()); n += a.size
    # Mean = total of all pixels divided by how many pixels there were.
    mean = s / n
    # Std via the formula sqrt(E[x^2] - E[x]^2); clamp to a tiny floor so we
    # never divide by zero later when standardising.
    std = max((ssq / n - mean ** 2) ** 0.5, 1e-3)
    # Hand back the measured statistics.
    return mean, std


def make_dataloaders(data_root: str | Path, classes: list[str],
                     batch_size: int = 32, num_workers: int = 0,
                     auto_stats: bool = True):
    """Convenience helper returning (train_loader, val_loader).

    With `auto_stats=True` (default) the normalisation mean/std are measured
    from the training split, so the same code works for synthetic OR real data.
    The chosen stats are accessible via `train_loader.dataset.mean / .std`.
    """
    # Normalise the data root to a Path so we can join sub-paths cleanly.
    root = Path(data_root)
    # Either measure the mean/std from the training data (recommended)...
    if auto_stats:
        mean, std = compute_norm_stats(root / "train", classes)
    # ...or fall back to the hard-coded constants defined at the top of the file.
    else:
        mean, std = IMG_MEAN, IMG_STD

    # Training set: augmentation ON so the model sees varied, harder examples.
    train_ds = GrayFolderDataset(root / "train", classes, augment=True, mean=mean, std=std)
    # Validation set: augmentation OFF so we evaluate on clean, unchanged images.
    val_ds = GrayFolderDataset(root / "val", classes, augment=False, mean=mean, std=std)

    # DataLoader batches samples together and (for training) shuffles them each
    # epoch. Batching makes training efficient; shuffling stops the model from
    # learning the order of the data instead of the actual content.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    # Validation loader: no shuffle needed since we only measure performance here.
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    # Return both loaders for the training loop to consume.
    return train_loader, val_loader
