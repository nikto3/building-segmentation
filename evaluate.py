"""Evaluate a trained model on the test split.

Basic usage (single mask folder from the config):
    python evaluate.py --config configs/segformer_b3_segfvg.yaml \
        --checkpoint outputs/segformer_b3_segfvg/checkpoints/best.pth

Evaluate the same checkpoint against several mask variants at once:
    python evaluate.py --config configs/segformer_b3_custom.yaml \
        --checkpoint outputs/segformer_b3_custom/checkpoints/best.pth \
        --test-masks masks_raw masks_mask_consensus masks_object_consensus masks_reannotated

Save prediction images:
    python evaluate.py --config configs/segformer_b3_segfvg.yaml \
        --checkpoint outputs/segformer_b3_segfvg/checkpoints/best.pth --save-preds

Results go to outputs/<config name>/metrics/ and outputs/<config name>/predictions/
unless --output-dir is given.
"""

import argparse
import os

import pandas as pd
import torch
from torchvision.transforms import v2
from tqdm import tqdm

from dataset import build_test_loader
from model import build_model
from utils import BinaryMetrics, ObjectMetrics, default_output_dir, load_checkpoint, load_config
from visualize import save_prediction_grid


@torch.no_grad()
def evaluate(model, loader, device, center_crop_size, threshold=0.5, num_vis=0):
    """Run evaluation over a test loader.

    Pixel-level and object-level metrics are accumulated batch by batch. Only the
    first `num_vis` images are kept in memory (on CPU) for visualization.

    Returns:
        metrics: dict with iou, precision, recall, f1 (pixel level) and
                 obj_precision, obj_recall, obj_f1 (object level)
        vis: dict with "images" (N, 3, H, W), "masks" (N, H, W), "preds" (N, H, W)
             and "filenames", or None if num_vis == 0
    """
    model.eval()
    center_crop = v2.CenterCrop(center_crop_size)
    metrics = BinaryMetrics(threshold)
    obj_metrics = ObjectMetrics(threshold)
    vis = {"images": [], "masks": [], "preds": [], "filenames": []}

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        probs = torch.sigmoid(center_crop(model(images))).squeeze(1)  # (B, H, W)
        masks = center_crop(masks)                                     # (B, H, W)
        metrics.update(probs, masks)
        obj_metrics.update(probs, masks)

        if len(vis["images"]) < num_vis:
            n = min(num_vis - len(vis["images"]), probs.shape[0])
            vis["images"].extend(center_crop(images)[:n].cpu())
            vis["masks"].extend(masks[:n].cpu())
            vis["preds"].extend((probs[:n] >= threshold).cpu())
            vis["filenames"].extend(batch["filename"][:n])

    results = {**metrics.compute(), **obj_metrics.compute()}
    if num_vis == 0 or not vis["images"]:
        return results, None
    return results, {
        "images": torch.stack(vis["images"]),
        "masks": torch.stack(vis["masks"]),
        "preds": torch.stack(vis["preds"]),
        "filenames": vis["filenames"],
    }


def evaluate_mask_folder(cfg, model, device, mask_folder, out_dir, save_preds, num_vis):
    """Evaluate one mask folder and (optionally) save prediction visualizations."""
    loader = build_test_loader(cfg, mask_folder)
    print(f"\n[{mask_folder}] {len(loader.dataset)} test images")

    metrics, vis = evaluate(
        model, loader, device,
        center_crop_size=cfg["evaluating"]["center_crop"],
        threshold=cfg["training"]["threshold"],
        num_vis=num_vis if save_preds else 0,
    )

    print(f"  IoU: {metrics['iou']:.4f}  |  Precision: {metrics['precision']:.4f}  "
          f"|  Recall: {metrics['recall']:.4f}  |  F1: {metrics['f1']:.4f}")
    print(f"  Object level  -  Precision: {metrics['obj_precision']:.4f}  "
          f"|  Recall: {metrics['obj_recall']:.4f}  |  F1: {metrics['obj_f1']:.4f}")

    metrics_dir = os.path.join(out_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(os.path.join(metrics_dir, f"{mask_folder}.csv"), index=False)

    if vis is not None:
        pred_dir = os.path.join(out_dir, "predictions", mask_folder)
        save_prediction_grid(vis["images"], vis["masks"], vis["preds"], pred_dir, vis["filenames"])
        print(f"  Saved {len(vis['images'])} visualizations to {pred_dir}/")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate segmentation model")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--test-masks", type=str, nargs="+", default=None,
        help="One or more mask subfolders to evaluate against. "
             "Defaults to the 'data.masks' folder from the config.",
    )
    parser.add_argument("--save-preds", action="store_true")
    parser.add_argument("--num-vis", type=int, default=8)
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Defaults to outputs/<config name>")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = args.output_dir or default_output_dir(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model)

    mask_folders = args.test_masks or [cfg["data"]["masks"]]

    results = {}
    for mask_folder in mask_folders:
        results[mask_folder] = evaluate_mask_folder(
            cfg, model, device, mask_folder, out_dir, args.save_preds, args.num_vis,
        )

    if len(mask_folders) > 1:
        print("\nSummary")
        cols = ["iou", "precision", "recall", "f1", "obj_precision", "obj_recall", "obj_f1"]
        heads = ["IoU", "Prec", "Recall", "F1", "O.Prec", "O.Recall", "O.F1"]
        print(f"{'Mask folder':<26}" + "".join(f"{h:>10}" for h in heads))
        for mask_folder, m in results.items():
            print(f"{mask_folder:<26}" + "".join(f"{m[c]:>10.4f}" for c in cols))

        summary = pd.DataFrame.from_dict(results, orient="index")
        summary.index.name = "mask_folder"
        summary_path = os.path.join(out_dir, "metrics", "summary.csv")
        summary.to_csv(summary_path)
        print(f"\nSaved combined summary to {summary_path}")


if __name__ == "__main__":
    main()
