"""
predict.py
==========
Use a trained model to identify the class of NEW, unseen grayscale images.

This is the "show how the system can identify new images" part of the task.

Run from the project root::

    python -m src.predict data/new_samples            # a whole folder
    python -m src.predict path/to/one_image.png       # a single image

It prints the predicted class and the full probability distribution.
"""
# Lets us write modern type hints (like "str | Path") even on older Python versions.
# This is a "from the future" import and must stay at the very top of the file.
from __future__ import annotations

# Standard-library tool for reading command-line arguments (e.g. the path the user typed).
import argparse
# Path is an object-oriented way to work with file/folder paths; cleaner than raw strings.
from pathlib import Path

# NumPy handles fast number-crunching on arrays (here: the image's pixel grid).
import numpy as np
# PyTorch is the deep-learning library that runs our neural network (the "model").
import torch
# Functional helpers from PyTorch; we use F.softmax to turn raw scores into probabilities.
import torch.nn.functional as F
# PIL (Pillow) opens image files (PNG, JPG, ...) so we can read their pixels.
from PIL import Image

# Reuse the EXACT normalisation numbers (mean/std) that were used when training the model.
# Using the same numbers at inference time is critical so the input "looks the same" to it.
from .dataset import IMG_MEAN, IMG_STD
# Factory that builds the same network architecture the model was trained with.
from .model import build_model
# Helper that picks the best available hardware to run on (GPU if present, else CPU).
from .utils import get_device


def load_model(model_path="models/sat_cnn.pt", device=None):
    """Restore a trained model, its class list, and its normalisation stats."""
    # If the caller didn't say which device to use, ask the helper to pick one (GPU/CPU).
    device = device or get_device()
    # Load the saved "checkpoint" file. A checkpoint is a dictionary that was written to disk
    # during training; it holds the learned weights plus extra info we stashed alongside them.
    # map_location=device makes sure the data lands on the device we're going to run on.
    ckpt = torch.load(model_path, map_location=device)
    # Pull out the list of class names (e.g. ["forest", "water", ...]) saved in the checkpoint.
    # The ORDER matters: index 0 is the first class, index 1 the second, and so on.
    classes = ckpt["classes"]
    # Rebuild an empty network with the right shape: it must have one output per class.
    model = build_model(num_classes=len(classes), device=device)
    # Pour the learned weights ("state_dict") into that empty network so it knows what it learned.
    model.load_state_dict(ckpt["state_dict"])
    # Switch to evaluation mode. This disables training-only behaviour (dropout, batch-norm
    # updates) so predictions are stable and repeatable. ALWAYS do this before inference.
    model.eval()
    # Carry the train-time normalisation so inference matches exactly.
    # We try to read the saved mean/std; if missing, fall back to the project defaults.
    norm = ckpt.get("norm", {"mean": IMG_MEAN, "std": IMG_STD})
    # Stash those numbers onto the model object so later code can grab them easily.
    model.img_mean, model.img_std = norm["mean"], norm["std"]
    # Hand back everything the rest of the program needs to make predictions.
    return model, classes, device


def preprocess(path: str | Path, mean: float = IMG_MEAN, std: float = IMG_STD) -> torch.Tensor:
    """Load one PNG and apply the SAME preprocessing used during training."""
    # Open the image and convert("L") forces it to a single grayscale channel (L = luminance).
    # Read the pixels into a NumPy array of floats, then divide by 255 so values land in 0..1.
    # Models train on 0..1 inputs, so new images must be scaled the same way.
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    # Normalise: subtract the dataset mean and divide by the standard deviation.
    # This is the IDENTICAL transform used in training. If we skipped or changed it, the pixels
    # would be on a different scale than the model expects and predictions would be garbage.
    arr = (arr - mean) / std
    # Turn the NumPy array into a torch tensor, then add two extra leading dimensions:
    # the model expects shape (batch, channels, height, width). unsqueeze(0) twice adds a
    # batch dimension (1 image) and a channel dimension (1 grayscale channel) -> (1, 1, H, W).
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)   # (1, 1, H, W)


# This decorator tells PyTorch "we are only predicting, not training", so it skips tracking
# gradients. That makes inference faster and uses less memory. Always use it for prediction.
@torch.no_grad()
def predict_image(model, classes, device, path: str | Path) -> dict:
    """Return {'pred': class, 'probs': {class: prob, ...}} for one image."""
    # Read the mean/std we stored on the model earlier; fall back to defaults if not present.
    mean = getattr(model, "img_mean", IMG_MEAN)
    std = getattr(model, "img_std", IMG_STD)
    # Preprocess the image into a tensor and move it to the same device the model lives on.
    # (Model and data must be on the same device, or PyTorch raises an error.)
    x = preprocess(path, mean, std).to(device)
    # model(x) produces raw scores ("logits"), one per class. softmax turns those scores into
    # probabilities that are all positive and sum to 1.0 (dim=1 = across the class dimension).
    # .cpu() brings the result back from GPU to CPU; .numpy() converts to a NumPy array;
    # .ravel() flattens the (1, num_classes) array into a simple 1-D list of probabilities.
    probs = F.softmax(model(x), dim=1).cpu().numpy().ravel()
    # argmax returns the INDEX of the largest probability = the model's chosen class.
    idx = int(probs.argmax())
    # Package the result into a tidy dictionary for the caller to use or print.
    return {
        # The image's path, kept as a plain string for display.
        "path": str(path),
        # Look up the class NAME at that winning index (this is the predicted label).
        "pred": classes[idx],
        # "Confidence" = the probability of the chosen class. Closer to 1.0 means more certain;
        # near 1/num_classes means the model is basically guessing.
        "confidence": float(probs[idx]),
        # The FULL probability distribution: pair each class name with its probability.
        # zip lines up classes and probs by position; this shows how sure the model is overall.
        "probs": {c: float(p) for c, p in zip(classes, probs)},
    }


def predict_path(target: str | Path, model_path="models/sat_cnn.pt") -> list[dict]:
    """Classify a single image file or every PNG in a folder."""
    # Load the model once up front, then reuse it for every image (loading is the slow part).
    model, classes, device = load_model(model_path)
    # Wrap whatever the user passed in a Path object so we can inspect it.
    target = Path(target)
    # Folder-vs-single-file logic: if the target is a directory, collect every .png inside it
    # (sorted for a stable, predictable order); otherwise treat the target as one image file.
    # Either way, "paths" ends up as a list we can loop over uniformly.
    paths = sorted(target.glob("*.png")) if target.is_dir() else [target]

    # We'll collect one result dictionary per image here.
    results = []
    # Walk through each image path one at a time.
    for p in paths:
        # Run the model on this single image and get back the prediction dictionary.
        r = predict_image(model, classes, device, p)
        # Keep the result so the function can return them all at the end.
        results.append(r)
        # If the filename encodes the truth (our demo: name__true-<cls>.png),
        # show whether the prediction was correct.
        # Start by assuming we don't know the true label.
        true = None
        # p.stem is the filename without its extension. If it contains our marker "__true-",
        # the real class is whatever follows it, so we can check the prediction against it.
        if "__true-" in p.stem:
            true = p.stem.split("__true-")[-1]
        # Build a small status note: blank if we have no truth to compare against, "OK" if the
        # prediction matched the truth, or an "X" plus the real label if it was wrong.
        mark = "" if true is None else ("  OK" if true == r["pred"] else "  X (true=%s)" % true)
        # Print a neatly aligned line: filename, predicted class, confidence, and the status mark.
        # The :32s / :8s pad text to fixed widths; :.2f shows confidence to two decimals.
        print(f"{p.name:32s} -> {r['pred']:8s}  (conf {r['confidence']:.2f}){mark}")
    # Hand back the full list of results in case the caller wants to use them programmatically.
    return results


def main():
    # Set up the command-line interface and describe what this script does.
    ap = argparse.ArgumentParser(description="Classify new grayscale satellite images")
    # A required positional argument: the image file or folder the user wants classified.
    ap.add_argument("target", help="image file or folder of .png images")
    # An optional flag for the model file; defaults to the standard saved-model location.
    ap.add_argument("--model", default="models/sat_cnn.pt")
    # Read what the user actually typed on the command line into "args".
    args = ap.parse_args()
    # Kick off the real work using those arguments.
    predict_path(args.target, args.model)


# This block runs only when the file is executed directly (python -m src.predict ...),
# not when it is imported by another module. It's the program's entry point.
if __name__ == "__main__":
    main()
