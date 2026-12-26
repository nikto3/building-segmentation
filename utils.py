"""Utility functions: metrics, checkpointing, seeding, logging, config."""

import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from skimage.measure import label


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(os.path.expandvars(f.read()))


def default_output_dir(config_path: str) -> str:
    """outputs/<config file name without extension>, e.g. outputs/segformer_b3_segfvg."""
    return os.path.join("outputs", Path(config_path).stem)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed numpy/random inside DataLoader workers (augmentations use them)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def setup_logging(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("segmentation")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(console)
    fh = logging.FileHandler(os.path.join(log_dir, "train.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------
# Binary segmentation metrics
# ---------------------------------------------------------------
# Metrics are computed over all pixels of the whole split (TP/FP/FN are
# summed across images first), not averaged per image. Counts are
# accumulated batch by batch so full-resolution predictions never have
# to be kept in memory.

class BinaryMetrics:
    """Accumulates TP/FP/FN over batches and reports IoU, precision, recall, F1."""

    def __init__(self, threshold: float = 0.5, eps: float = 1e-7):
        self.threshold = threshold
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0

    @torch.no_grad()
    def update(self, probs: torch.Tensor, targets: torch.Tensor) -> None:
        """probs: sigmoid probabilities, targets: binary 0/1, any matching shape."""
        pred_mask = probs >= self.threshold
        target_mask = targets.reshape(probs.shape) >= 0.5
        self.tp += (pred_mask & target_mask).sum().item()
        self.fp += (pred_mask & ~target_mask).sum().item()
        self.fn += (~pred_mask & target_mask).sum().item()

    def compute(self) -> dict:
        tp, fp, fn, eps = self.tp, self.fp, self.fn, self.eps
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------
# Object-level metrics
# ---------------------------------------------------------------
# An "object" is a connected component (8-connectivity) of a binary mask.
#   - object precision: share of predicted objects whose area is covered by
#     the ground truth mask by more than `coverage` (default 0.5)
#   - object recall: share of ground-truth objects whose area is covered by
#     the predicted mask by more than `coverage`
#   - object F1: harmonic mean of the two
# Objects are counted over the whole split (not averaged per image). These
# measure whether a building is found at all, not how precisely its outline
# matches, so they are less strict than the pixel metrics.

def count_covered_objects(source: np.ndarray, reference: np.ndarray, coverage: float = 0.5) -> tuple:
    """Count connected components of `source` covered by `reference` by more than `coverage`.

    Args:
        source: (H, W) binary mask whose objects are counted.
        reference: (H, W) binary mask used to check coverage.

    Returns:
        (covered_objects, total_objects)
    """
    components = label(source.astype(bool), connectivity=2)
    n = int(components.max())
    if n == 0:
        return 0, 0
    flat = components.ravel()
    area = np.bincount(flat, minlength=n + 1)[1:]
    overlap = np.bincount(flat, weights=reference.astype(bool).ravel(), minlength=n + 1)[1:]
    return int((overlap / (area + 1e-6) > coverage).sum()), n


class ObjectMetrics:
    """Accumulates object-level precision / recall / F1 over a split, image by image."""

    def __init__(self, threshold: float = 0.5, coverage: float = 0.5):
        self.threshold = threshold
        self.coverage = coverage
        self.reset()

    def reset(self) -> None:
        self.pred_found = self.pred_total = 0
        self.gt_found = self.gt_total = 0

    def update(self, probs: torch.Tensor, targets: torch.Tensor) -> None:
        """probs, targets: (B, H, W) or (H, W) tensors."""
        preds = (probs >= self.threshold).cpu().numpy()
        gts = (targets.reshape(probs.shape) >= 0.5).cpu().numpy()
        if preds.ndim == 2:
            preds, gts = preds[None], gts[None]
        for pred, gt in zip(preds, gts):
            found, total = count_covered_objects(pred, gt, self.coverage)
            self.pred_found += found
            self.pred_total += total
            found, total = count_covered_objects(gt, pred, self.coverage)
            self.gt_found += found
            self.gt_total += total

    def compute(self) -> dict:
        precision = self.pred_found / self.pred_total if self.pred_total else 0.0
        recall = self.gt_found / self.gt_total if self.gt_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"obj_precision": precision, "obj_recall": recall, "obj_f1": f1}


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict:
    """One-shot version of BinaryMetrics for tensors that are already in memory."""
    m = BinaryMetrics(threshold)
    m.update(preds, targets)
    return m.compute()


# ---------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------

def save_checkpoint(path: str, model, optimizer, epoch: int, best_score: float, history: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_score": best_score,
        "history": history,
    }, path)


def load_checkpoint(path: str, model, optimizer=None) -> dict:
    # weights_only=False: the checkpoint also stores the optimizer state and
    # training history. 
    # Also accepts a plain state_dict saved with torch.save(model.state_dict(), path),
    # e.g. the .pt files from the original thesis runs.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in ckpt:
        model.load_state_dict(ckpt)
        return {"epoch": -1}
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt
