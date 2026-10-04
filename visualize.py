"""Visualization utilities for predictions and training curves (used by evaluate.py and train.py)."""

import os
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # no display needed (works on HPC nodes)
import matplotlib.pyplot as plt
import numpy as np
import torch


MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def denormalize(image: torch.Tensor) -> np.ndarray:
    """Convert a normalized (C, H, W) tensor back to a displayable (H, W, 3) uint8 image."""
    img = image.numpy().transpose(1, 2, 0)   # (H, W, 3)
    img = img * STD + MEAN
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def mask_overlay(image: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha=0.4) -> np.ndarray:
    """Overlay a binary mask on an image with transparency."""
    overlay = image.copy()
    m = mask.astype(bool)
    overlay[m] = ((1 - alpha) * overlay[m] + alpha * np.array(color)).astype(np.uint8)
    return overlay


def save_prediction_grid(
    images: torch.Tensor,
    masks: torch.Tensor,
    preds: torch.Tensor,
    output_dir: str,
    filenames: Optional[Sequence[str]] = None,
) -> None:
    """Save one figure per sample: input, ground truth overlay, prediction overlay.

    Args:
        images: (N, 3, H, W) normalized image tensors.
        masks: (N, H, W) binary ground truth masks.
        preds: (N, H, W) binary predicted masks.
        output_dir: Directory to save images.
        filenames: Optional source filenames, used in figure titles and output names.
    """
    os.makedirs(output_dir, exist_ok=True)

    n = min(len(images), 16)  # cap at 16

    for i in range(n):
        img = denormalize(images[i])
        gt = masks[i].numpy()
        pred = preds[i].numpy()

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")

        axes[0].imshow(img)
        axes[0].set_title("Input")
        axes[0].axis("off")

        axes[1].imshow(mask_overlay(img, gt, color=(0, 255, 0)))
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        axes[2].imshow(mask_overlay(img, pred, color=(255, 0, 0)))
        axes[2].set_title("Prediction")
        axes[2].axis("off")

        name = os.path.splitext(filenames[i])[0] if filenames else f"{i:03d}"
        fig.savefig(os.path.join(output_dir, f"pred_{name}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_training_curve(
    train_losses: list,
    val_losses: list,
    val_ious: list,
    output_path: str = "training_curve.png",
) -> None:
    """Plot training/val loss and IoU curves."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")

    ax1.plot(epochs, train_losses, label="Train")
    ax1.plot(epochs, val_losses, label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_ious, label="IoU", color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation IoU")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curve to {output_path}")
