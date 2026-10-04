"""Dataset classes for aerial image segmentation.

Data layout used in the thesis experiments:

    data/<dataset>/
    ├── images/              # all aerial tiles (shared across splits)
    ├── masks*/              # one or more mask folders (mask variants)
    ├── train.txt            # filenames for each split
    ├── val.txt
    └── test.txt

The image folder, mask folder and split files are all set in the config.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from transforms import get_train_transforms, get_val_transforms
from utils import seed_worker


class SegmentationDataset(Dataset):
    """Loads aerial images and the corresponding binary masks.

    Args:
        image_dir: Folder containing all images.
        mask_dir: Folder containing masks (same filenames as the images).
        split_file: .txt file listing the filenames of this split, one per line.
        transform: Albumentations transform pipeline.
    """

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        split_file: str,
        transform: Optional[Callable] = None,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        with open(split_file) as f:
            self.filenames = sorted(line.strip() for line in f if line.strip())

        if not self.filenames:
            raise ValueError(f"No filenames found in {split_file}")

        missing = [n for n in self.filenames if not (self.mask_dir / n).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} masks listed in {split_file} are missing from {self.mask_dir} "
                f"(first: {missing[0]})"
            )

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> dict:
        filename = self.filenames[idx]

        image = np.array(Image.open(self.image_dir / filename).convert("RGB"))
        mask = np.array(Image.open(self.mask_dir / filename).convert("L"))

        # Binarize: 0-255 masks use a threshold of 128
        if mask.max() > 1:
            mask = (mask >= 128).astype(np.uint8)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]          # (3, H, W) float tensor
            mask = transformed["mask"]            # (H, W) tensor
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask)

        return {"image": image, "mask": mask.float(), "filename": filename}


def _split_path(data: dict, split: str) -> Path:
    """Split file for 'train' / 'val' / 'test'. Defaults to <split>.txt in the data dir."""
    return Path(data["dir"]) / data.get(f"{split}_split", f"{split}.txt")


def _loader_kwargs(cfg: dict) -> dict:
    num_workers = cfg["data"].get("num_workers", 4)
    generator = torch.Generator()
    generator.manual_seed(cfg["training"].get("seed", 0))
    return dict(
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def build_dataloaders(cfg: dict) -> tuple:
    """Create train and val DataLoaders from a config.

    Returns:
        (train_loader, val_loader)
    """
    data = cfg["data"]
    base = Path(data["dir"])
    image_dir = base / data["images"]
    mask_dir = base / data["masks"]
    pad_divisor = data.get("pad_divisor", 32)

    train_dataset = SegmentationDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        split_file=_split_path(data, "train"),
        transform=get_train_transforms(data["img_size"]),
    )
    val_dataset = SegmentationDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        split_file=_split_path(data, "val"),
        transform=get_val_transforms(pad_divisor),
    )

    kwargs = _loader_kwargs(cfg)
    train_loader = DataLoader(
        train_dataset, batch_size=cfg["training"]["batch_size"],
        shuffle=True, **kwargs,
    )
    # Full-resolution tiles: validation always runs with batch size 1
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, **kwargs)
    return train_loader, val_loader


def build_test_loader(cfg: dict, mask_folder: str) -> DataLoader:
    """Build a test DataLoader for a specific mask folder.

    Used for the experiment where one checkpoint is evaluated against several
    mask variants. Call once per mask folder.

    Args:
        cfg: Parsed config dict.
        mask_folder: Name of the mask subfolder (e.g. "masks_reannotated").
    """
    data = cfg["data"]
    base = Path(data["dir"])

    dataset = SegmentationDataset(
        image_dir=base / data["images"],
        mask_dir=base / mask_folder,
        split_file=_split_path(data, "test"),
        transform=get_val_transforms(data.get("pad_divisor", 32)),
    )
    return DataLoader(dataset, batch_size=1, shuffle=False, **_loader_kwargs(cfg))
