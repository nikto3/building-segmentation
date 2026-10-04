"""Training script for building segmentation.

Usage:
    python train.py --config configs/segformer_b3_segfvg.yaml
    python train.py --config configs/segformer_b3_segfvg.yaml \
        --resume outputs/segformer_b3_segfvg/checkpoints/last.pth

Everything a run produces (checkpoints, log, training curve) goes to
outputs/<config name>/ unless --output-dir is given.

The learning rate is constant (no scheduler), and best.pth is the epoch with the
lowest validation loss (set training.select_best_by: val_iou to use IoU instead).
"""

import argparse
import os
import shutil

import segmentation_models_pytorch as smp
import torch
from torch.optim import Adam, AdamW
from torchvision.transforms import v2
from tqdm import tqdm

from dataset import build_dataloaders
from model import build_model
from utils import (
    BinaryMetrics, default_output_dir, load_checkpoint, load_config,
    save_checkpoint, set_seed, setup_logging,
)
from visualize import plot_training_curve

OPTIMIZERS = {"adam": Adam, "adamw": AdamW}


def build_optimizer(cfg: dict, model: torch.nn.Module) -> torch.optim.Optimizer:
    t = cfg["training"]
    name = t.get("optimizer", "adam").lower()
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {name!r} (expected one of {list(OPTIMIZERS)})")
    return OPTIMIZERS[name](model.parameters(), lr=float(t["lr"]), weight_decay=float(t.get("weight_decay", 0.0)))


def load_init_weights(model: torch.nn.Module, path: str) -> None:
    """Initialise the whole model (encoder + decoder) from a previous run, e.g. the SegFVG model.

    Accepts a checkpoint saved by this repo or a plain state_dict (.pt) saved with
    torch.save(model.state_dict(), path).
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Training", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device, center_crop_size, threshold=0.5):
    """Validate on padded full tiles; predictions are centre-cropped back to the original size."""
    model.eval()
    center_crop = v2.CenterCrop(center_crop_size)
    metrics = BinaryMetrics(threshold)
    total_loss = 0.0

    for batch in tqdm(loader, desc="Validation", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        logits = center_crop(model(images)).contiguous()      # (B, 1, H, W)
        masks = center_crop(masks).unsqueeze(1).contiguous()  # (B, 1, H, W)

        total_loss += criterion(logits, masks).item()
        metrics.update(torch.sigmoid(logits), masks)

    results = metrics.compute()
    results["loss"] = total_loss / len(loader)
    return results


def main():
    parser = argparse.ArgumentParser(description="Train SegFormer for building segmentation")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None, help="Path to a last.pth checkpoint")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Defaults to outputs/<config name>")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = args.output_dir or default_output_dir(args.config)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    saved_cfg = os.path.join(out_dir, "config.yaml")
    if os.path.abspath(args.config) != os.path.abspath(saved_cfg):
        shutil.copy(args.config, saved_cfg)  # keep the exact config next to the run's outputs

    set_seed(cfg["training"]["seed"])
    logger = setup_logging(out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Config:  {args.config}")
    logger.info(f"Output:  {out_dir}")
    logger.info(f"Device:  {device}")
    logger.info(f"Encoder: {cfg['model']['encoder']}")
    logger.info(f"Decoder: {cfg['model']['decoder']}")

    # Data
    train_loader, val_loader = build_dataloaders(cfg)
    logger.info(f"Train: {len(train_loader.dataset)} images, Val: {len(val_loader.dataset)} images")

    # Model
    model = build_model(cfg).to(device)
    init_weights = cfg["model"].get("init_weights")
    if init_weights and not args.resume:
        load_init_weights(model, init_weights)
        logger.info(f"Initialised from: {init_weights}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {trainable:,}")

    criterion = smp.losses.DiceLoss(mode="binary", from_logits=True)
    optimizer = build_optimizer(cfg, model)
    logger.info(f"Optimizer: {type(optimizer).__name__}")

    num_epochs = cfg["training"]["epochs"]
    threshold = cfg["training"]["threshold"]
    center_crop_size = cfg["evaluating"]["center_crop"]

    select_by = cfg["training"].get("select_best_by", "val_loss")
    if select_by not in ("val_loss", "val_iou"):
        raise ValueError(f"select_best_by must be 'val_loss' or 'val_iou', got {select_by!r}")
    higher_is_better = select_by == "val_iou"
    logger.info(f"Best model selected by: {select_by}")

    def is_better(value, best):
        return value > best if higher_is_better else value < best

    # Resume
    start_epoch = 0
    best_score = float("-inf") if higher_is_better else float("inf")
    history = {"train_loss": [], "val_loss": [], "val_iou": []}
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer)
        start_epoch = ckpt["epoch"] + 1
        best_score = ckpt.get("best_score", best_score)
        history = ckpt.get("history", history)
        logger.info(f"Resumed from epoch {start_epoch}, best {select_by}: {best_score:.4f}")

    for epoch in range(start_epoch, num_epochs):
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device, center_crop_size, threshold)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_iou"].append(val_metrics["iou"])

        logger.info(
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f} | "
            f"IoU: {val_metrics['iou']:.4f} | "
            f"F1: {val_metrics['f1']:.4f}"
        )

        score = val_metrics["loss"] if select_by == "val_loss" else val_metrics["iou"]
        if is_better(score, best_score):
            best_score = score
            save_checkpoint(os.path.join(ckpt_dir, "best.pth"), model, optimizer, epoch, best_score, history)
            logger.info(f"New best {select_by}: {best_score:.4f} (epoch {epoch + 1})")

        # Saved after the best-model check so last.pth always holds the current best score
        save_checkpoint(os.path.join(ckpt_dir, "last.pth"), model, optimizer, epoch, best_score, history)

    if history["train_loss"]:
        plot_training_curve(
            history["train_loss"], history["val_loss"], history["val_iou"],
            output_path=os.path.join(out_dir, "training_curve.png"),
        )
    logger.info(f"Best {select_by}: {best_score:.4f}")


if __name__ == "__main__":
    main()
