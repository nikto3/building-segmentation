"""Smoke test: creates tiny synthetic data and runs 2 epochs of training + evaluation.

Run this to verify everything is wired up before using real data:
    python smoke_test.py

It uses the smallest SegFormer encoder (mit-b0, downloaded from the Hugging Face
Hub on first run) and the PixelShuffle decoder, and covers training, evaluation
(pixel and object metrics), saving predictions, resuming, and fine-tuning from
saved weights.
All temporary files are written to data/_smoke_test and outputs/_smoke_test and
deleted at the end (pass --keep to inspect them).
"""

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import yaml
from PIL import Image

DATA_DIR = "data/_smoke_test"
OUT_DIR = "outputs/_smoke_test"
CONFIG_PATH = os.path.join(OUT_DIR, "config.yaml")


def create_fake_data(base_dir=DATA_DIR, n_train=8, n_val=2, n_test=2, size=500):
    """Generate random RGB images and binary masks (0/255).

    size=500 is deliberately not a multiple of 32, so the pad + centre-crop path is tested.
    """
    os.makedirs(os.path.join(base_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "masks"), exist_ok=True)
    rng = np.random.default_rng(0)
    for split, count in [("train", n_train), ("val", n_val), ("test", n_test)]:
        filenames = []
        for i in range(count):
            fname = f"{split}_{i:03d}.png"
            filenames.append(fname)
            img = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            Image.fromarray(img).save(os.path.join(base_dir, "images", fname))
            mask = (rng.random((size, size)) > 0.5).astype(np.uint8) * 255
            Image.fromarray(mask).save(os.path.join(base_dir, "masks", fname))

        with open(os.path.join(base_dir, f"{split}.txt"), "w") as f:
            f.write("\n".join(filenames) + "\n")


def run(args: list) -> None:
    print("$", " ".join(args))
    subprocess.run([sys.executable, *args], check=True) 


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="Keep the synthetic data and outputs")
    args = parser.parse_args()

    print("Creating synthetic data...")
    create_fake_data()

    cfg = {
        "model": {
            "encoder": "nvidia/mit-b0",
            "encoder_channels": [32, 64, 160, 256],
            "decoder": "pixelshuffle",
            "decoder_channels": 256,
            "decoder_dropout": 0.1,
            "num_classes": 1,
        },
        "data": {
            "dir": DATA_DIR,
            "images": "images",
            "masks": "masks",
            "img_size": 256,
            "pad_divisor": 32,
            "num_workers": 0,
        },
        "training": {
            "batch_size": 2,
            "lr": 1e-4,
            "epochs": 2,
            "optimizer": "adam",
            "seed": 42,
            "threshold": 0.5,
        },
        "evaluating": {"center_crop": 500},
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(cfg, f)

    try:
        print("\n--- Training (2 epochs) ---")
        run(["train.py", "--config", CONFIG_PATH, "--output-dir", OUT_DIR])

        print("\n--- Evaluation ---")
        run(["evaluate.py", "--config", CONFIG_PATH, "--output-dir", OUT_DIR,
             "--checkpoint", os.path.join(OUT_DIR, "checkpoints", "best.pth"),
             "--test-masks", "masks", "masks", "--save-preds", "--num-vis", "2"])

        print("\n--- Resume ---")
        cfg["training"]["epochs"] = 3
        with open(CONFIG_PATH, "w") as f:
            yaml.safe_dump(cfg, f)
        run(["train.py", "--config", CONFIG_PATH, "--output-dir", OUT_DIR,
             "--resume", os.path.join(OUT_DIR, "checkpoints", "last.pth")])

        print("\n--- Fine-tune from the trained weights (init_weights, best model by val IoU) ---")
        ft_dir = os.path.join(OUT_DIR, "finetune")
        ft_cfg = dict(cfg, model=dict(cfg["model"], init_weights=os.path.join(OUT_DIR, "checkpoints", "best.pth")),
                      training=dict(cfg["training"], epochs=1, select_best_by="val_iou"))
        ft_cfg_path = os.path.join(OUT_DIR, "config_finetune.yaml")
        with open(ft_cfg_path, "w") as f:
            yaml.safe_dump(ft_cfg, f)
        run(["train.py", "--config", ft_cfg_path, "--output-dir", ft_dir])

        expected = [
            "checkpoints/best.pth", "checkpoints/last.pth", "training_curve.png",
            "metrics/summary.csv", "predictions/masks/pred_test_000.png",
            "finetune/checkpoints/best.pth",
        ]
        missing = [p for p in expected if not os.path.exists(os.path.join(OUT_DIR, p))]
        if missing:
            raise RuntimeError(f"Expected outputs missing: {missing}")

        print("\n--- Smoke test passed ---")
    finally:
        if not args.keep:
            shutil.rmtree(DATA_DIR, ignore_errors=True)
            shutil.rmtree(OUT_DIR, ignore_errors=True)
            for parent in ("data", "outputs"):  # remove parents only if the smoke test created them empty
                if os.path.isdir(parent) and not os.listdir(parent):
                    os.rmdir(parent)


if __name__ == "__main__":
    main()
