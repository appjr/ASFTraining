"""
model.py
========
A small convolutional neural network (CNN) for single-channel (black & white)
satellite images.

The architecture is intentionally compact so it trains in seconds on CPU and is
easy to explain block-by-block:

    [Conv -> BatchNorm -> ReLU -> MaxPool]  x3      (feature extractor)
    AdaptiveAvgPool -> Flatten -> Dropout -> Linear (classifier head)

Key teaching points:
  * `in_channels=1` because we classify in black and white (one channel, not RGB).
  * BatchNorm stabilises training; Dropout fights over-fitting.
  * AdaptiveAvgPool makes the model size-agnostic: the SAME network works for
    64x64 inputs (EuroSAT) or larger tiles without changing the classifier.
"""
# Lets us use modern type-hint syntax (e.g. "str | torch.device") on older Pythons.
from __future__ import annotations

# `torch` is the core PyTorch library (tensors, the autograd engine, devices).
import torch
# `torch.nn` holds the neural-network building blocks (layers, containers, etc.).
import torch.nn as nn


def _block(in_ch: int, out_ch: int) -> nn.Sequential:
    """One convolutional stage that also halves the spatial resolution."""
    # `nn.Sequential` chains layers so the output of one is fed into the next,
    # in order. We return the whole stack as a single reusable module.
    return nn.Sequential(
        # Conv2d slides small learnable 3x3 filters over the image to detect
        # local patterns (edges, textures, etc.). It reads `in_ch` input
        # channels (feature maps) and produces `out_ch` output channels.
        # `padding=1` adds a 1-pixel border so a 3x3 kernel keeps the height
        # and width unchanged here (only MaxPool below shrinks them).
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        # BatchNorm normalises each channel (subtract mean, divide by std) over
        # the batch. This keeps activations well-scaled, which makes training
        # faster and more stable. `out_ch` = number of channels it normalises.
        nn.BatchNorm2d(out_ch),
        # ReLU is the activation function: it replaces every negative value with
        # 0 and leaves positives unchanged. This non-linearity lets the network
        # learn complex shapes. `inplace=True` overwrites the input to save RAM.
        nn.ReLU(inplace=True),
        # MaxPool with a 2x2 window keeps only the largest value in each 2x2
        # patch, halving both height and width (e.g. 32x32 -> 16x16). This
        # shrinks the data, keeps the strongest features, and adds robustness.
        nn.MaxPool2d(2),
    )


# Every PyTorch model subclasses `nn.Module`, which tracks the layers and their
# learnable parameters and gives us training/eval utilities for free.
class SatCNN(nn.Module):
    # `num_classes` = how many categories we predict (one score per class).
    # `in_channels=1` because our images are grayscale (one channel). A colour
    # RGB image would use 3; here a single brightness channel is enough.
    def __init__(self, num_classes: int = 4, in_channels: int = 1):
        # Always call the parent `nn.Module` initialiser first so PyTorch can
        # register the layers we are about to assign as attributes.
        super().__init__()
        # The "feature extractor": three conv blocks in a row. Each block keeps
        # the spatial size from the conv but halves it at the MaxPool, while the
        # channel count grows (1 -> 16 -> 32 -> 64), trading spatial detail for
        # richer, more abstract features. Comments show how a 64x64 input shrinks.
        self.features = nn.Sequential(
            _block(in_channels, 16),   # 64x64 -> 32x32  (1 channel  -> 16 channels)
            _block(16, 32),            # 32x32 -> 16x16  (16 channels -> 32 channels)
            _block(32, 64),            # 16x16 ->  8x8   (32 channels -> 64 channels)
        )
        # AdaptiveAvgPool2d(1) averages each channel down to a single number,
        # giving shape (N, 64, 1, 1) no matter the incoming height/width. This
        # makes the model size-agnostic: any input size lands on the same 64
        # values, so the classifier below never needs reshaping.
        self.pool = nn.AdaptiveAvgPool2d(1)   # -> (N, 64, 1, 1)
        # The "classifier head" turns those 64 features into class scores.
        self.classifier = nn.Sequential(
            # Flatten collapses (N, 64, 1, 1) into a flat (N, 64) vector so the
            # Linear layer can consume it (N = number of images in the batch).
            nn.Flatten(),
            # Dropout randomly zeroes 30% of the features during training only.
            # This stops the model relying on any single feature and reduces
            # over-fitting (memorising the training set instead of generalising).
            nn.Dropout(0.3),
            # The final Linear (fully-connected) layer maps the 64 features to
            # `num_classes` outputs: one raw score (logit) per class. The highest
            # score is the predicted class.
            nn.Linear(64, num_classes),
        )

    # `forward` defines how data flows through the network for one prediction.
    # `x` is the input batch with shape (N, 1, H, W).
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run the input through the three conv blocks -> shape (N, 64, 8, 8).
        x = self.features(x)
        # Pool each channel to one value -> shape (N, 64, 1, 1).
        x = self.pool(x)
        # Flatten + dropout + linear -> shape (N, num_classes): the class scores.
        return self.classifier(x)


# Convenience factory: build the model and move it onto the chosen device.
def build_model(num_classes: int = 4, device: str | torch.device = "cpu") -> SatCNN:
    # Create an instance of our CNN with the requested number of classes.
    model = SatCNN(num_classes=num_classes)
    # `.to(device)` moves all weights to "cpu" or a GPU like "cuda", then we
    # return the ready-to-use model.
    return model.to(device)
