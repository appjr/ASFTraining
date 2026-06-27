"""
eurosat.py
==========
Prepare a **black-and-white satellite** image dataset from EuroSAT.

EuroSAT is a public benchmark of ~27,000 real **Sentinel-2** satellite patches
(64x64) labelled with 10 land-cover classes. It needs no account — we download
it from Zenodo. Here we convert the RGB patches to **grayscale (black & white)**
and lay them out in the folder structure the rest of the project trains on:

    data/train/<class>/*.png
    data/val/<class>/*.png
    data/new_samples/*.png      # held-out, for the identify-new-images demo

Unlike SAR, these grayscale optical images are **recognizable**: you can see
forests, rivers, fields and buildings by eye.

Reference: Helber et al., "EuroSAT: A Novel Dataset and Deep Learning Benchmark
for Land Use and Land Cover Classification", 2019.  Data: https://zenodo.org/records/7711810
"""
# `from __future__ import annotations` lets us write modern type hints (like
# `str | Path`) even on older Python versions, by treating annotations as text.
from __future__ import annotations

# `random` gives us reproducible shuffling/sampling (we seed it for repeatability).
import random
# `zipfile` reads ZIP archives — EuroSAT is distributed as a single .zip file.
import zipfile
# `Path` is the modern, OS-independent way to build and manipulate file paths.
from pathlib import Path

# Pillow's `Image` is our image toolbox: open, convert color mode, resize, save.
from PIL import Image

# The exact public download link for the RGB version of the EuroSAT dataset.
EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
# File extensions we treat as images, so we can ignore README/txt/etc. files.
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# Acquire the raw data
# --------------------------------------------------------------------------- #
def download_and_extract(raw_dir: str | Path = "raw") -> Path:
    """Download EuroSAT (RGB) to `raw_dir` and unzip it. Returns the class root."""
    # Import `requests` lazily (only when downloading) so the file loads even
    # if `requests` isn't installed but you already have the data locally.
    import requests

    # Make sure the destination folder exists (create parent folders if needed).
    raw = Path(raw_dir); raw.mkdir(parents=True, exist_ok=True)
    # Where the downloaded ZIP will live on disk.
    zip_path = raw / "EuroSAT_RGB.zip"
    # Skip the (large) download if we already fetched the ZIP on a previous run.
    if not zip_path.exists():
        print(f"Downloading EuroSAT (~90 MB) from {EUROSAT_URL} ...")
        # `stream=True` downloads in pieces instead of loading 90 MB into RAM;
        # `timeout=600` aborts if the server stalls for too long (10 minutes).
        with requests.get(EUROSAT_URL, stream=True, timeout=600) as r:
            # Raise an error immediately if the HTTP request failed (e.g. 404).
            r.raise_for_status()
            # Open the ZIP file in binary write mode to receive raw bytes.
            with open(zip_path, "wb") as f:
                # Write the download one 1 MB chunk at a time (1 << 20 == 1048576).
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    print("Extracting ...")
    # Open the ZIP and unpack all of its contents into the raw folder.
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw)
    # Return the folder that actually holds the per-class image subfolders.
    return find_source(raw)


def find_source(raw_dir: str | Path = "raw") -> Path:
    """Locate the extracted EuroSAT class folders under `raw_dir`."""
    raw = Path(raw_dir)
    # Different EuroSAT downloads unzip to different folder names, so we try the
    # known candidates in order ("EuroSAT_RGB", legacy "2750", or raw itself).
    for cand in (raw / "EuroSAT_RGB", raw / "2750", raw):
        # A valid candidate is a directory that contains class subfolders, and at
        # least one of those subfolders actually holds image files.
        if cand.is_dir() and any(
            p.is_dir() and any(p.glob(f"*{e}") for e in IMG_EXTS) for p in cand.iterdir()
        ):
            return cand
    # If none of the candidates matched, the data isn't here yet — tell the user.
    raise FileNotFoundError(
        f"Could not find extracted EuroSAT under {raw}. "
        "Run download_and_extract() first.")


# --------------------------------------------------------------------------- #
# Build the train / val / new-sample split (grayscale)
# --------------------------------------------------------------------------- #
def prepare(src: str | Path | None = None, data_root: str | Path = "data",
            classes: list[str] | None = None, per_class: int = 400,
            val_frac: float = 0.2, n_new_per_class: int = 2,
            size: int = 64, seed: int = 42, overwrite: bool = True) -> dict:
    """Convert EuroSAT to grayscale PNGs split into train/val/new_samples.

    Parameters
    ----------
    per_class       : how many images per class to use (keeps the workshop fast;
                      EuroSAT has 2000-3000 per class — pass a big number for all).
    classes         : subset of class names to keep (default: all found).
    n_new_per_class : images held out for the "identify new images" demo.
    """
    # Use the source folder we were given, or auto-locate it if not provided.
    src = Path(src) if src else find_source()
    # The base folder where train/val/new_samples will be written.
    data_root = Path(data_root)
    # A private random generator seeded with `seed`: same seed -> same shuffle,
    # so everyone in the workshop gets an identical, reproducible split.
    rng = random.Random(seed)

    # Each subfolder of `src` is one land-cover class; sort for deterministic order.
    all_classes = sorted(d.name for d in src.iterdir() if d.is_dir())
    # Use the caller's chosen subset of classes, or fall back to all of them.
    classes = classes or all_classes

    # Start clean so we never mix old (e.g. synthetic) data with EuroSAT.
    if overwrite:
        # Delete any previously generated split folders before rebuilding.
        for split in ("train", "val", "new_samples"):
            d = data_root / split
            if d.exists():
                # `shutil.rmtree` removes a folder and everything inside it.
                import shutil
                shutil.rmtree(d)

    # We'll tally how many images land in train vs val for each class.
    counts = {"train": {}, "val": {}}
    # Process one class (one land-cover category) at a time.
    for cls in classes:
        # Gather this class's image files (sorted first for deterministic order).
        files = [p for p in sorted((src / cls).iterdir()) if p.suffix.lower() in IMG_EXTS]
        # Shuffle so the images we keep are a random, unbiased sample of the class.
        rng.shuffle(files)
        # Keep only as many images as we need: the per-class budget plus the
        # few held-out "new" demo images. This keeps the workshop fast.
        files = files[: per_class + n_new_per_class]

        # Set aside the first few images as unseen "new" samples for the demo.
        new_files = files[:n_new_per_class]
        # Everything else is used for training and validation.
        rest = files[n_new_per_class:]
        # Compute how many of the rest go to validation (e.g. 20% if val_frac=0.2).
        n_val = int(len(rest) * val_frac)
        # Split: the first slice is validation, the remainder is training.
        # Validation images are never trained on — they measure real performance.
        val_files, train_files = rest[:n_val], rest[n_val:]

        # Write out the train set and the val set using the same logic.
        for split, group in (("train", train_files), ("val", val_files)):
            # Each split gets its own per-class folder: data/<split>/<class>/.
            out = data_root / split / cls
            out.mkdir(parents=True, exist_ok=True)
            # Save each image as a zero-padded, numbered grayscale PNG.
            for i, p in enumerate(group):
                _save_gray(p, out / f"{cls}_{i:04d}.png", size)
            # Record how many images we actually wrote for this class/split.
            counts[split][cls] = len(group)

        # The held-out demo images all share one flat folder (no class subfolders).
        new_dir = data_root / "new_samples"
        new_dir.mkdir(parents=True, exist_ok=True)
        # Encode the true class in the filename (__true-<cls>) so the demo can
        # check whether the model's prediction was right.
        for i, p in enumerate(new_files):
            _save_gray(p, new_dir / f"{cls}_{i:02d}__true-{cls}.png", size)

    # Return a small summary dict describing the dataset we just built.
    return {"classes": classes, "counts": counts, "image_size": size,
            "n_new_per_class": n_new_per_class}


def _save_gray(src_path: Path, dst_path: Path, size: int) -> None:
    """Load an image, convert to grayscale (black & white), resize, save PNG."""
    # Open the image and convert it to mode "L" (Luminance) = single-channel
    # grayscale. We drop color so the model learns from shape/texture, not hue.
    img = Image.open(src_path).convert("L")
    # Only resize if the image isn't already the target size (avoids extra work).
    if img.size != (size, size):
        # BILINEAR resampling smoothly interpolates pixels when changing size.
        img = img.resize((size, size), Image.BILINEAR)
    # Write the processed image to disk as a PNG (lossless format).
    img.save(dst_path)


def ensure(data_root: str | Path = "data", raw_dir: str | Path = "raw", **kw) -> dict:
    """One-call setup: download EuroSAT if needed, then build the grayscale split."""
    # First try to reuse data we already downloaded (the fast path).
    try:
        src = find_source(raw_dir)
    # If it's missing, download and unzip it now (the first-run path).
    except FileNotFoundError:
        src = download_and_extract(raw_dir)
    # Either way, build the grayscale train/val/new_samples split. `**kw` forwards
    # any extra options (per_class, val_frac, size, ...) straight to prepare().
    return prepare(src, data_root, **kw)


# This block runs only when the file is executed directly (python eurosat.py),
# not when it's imported as a module by other code.
if __name__ == "__main__":
    # Do the full setup with default settings and capture the summary dict.
    summary = ensure()
    # Print a short report so the user can confirm the dataset looks right.
    print("Prepared black-and-white EuroSAT dataset:")
    print("classes:", summary["classes"])
    print("train counts:", summary["counts"]["train"])
