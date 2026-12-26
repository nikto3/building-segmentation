"""Training and evaluation augmentations (Albumentations)."""

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(img_size: int = 256) -> A.Compose:
    """Random rescale (factor 0.5-2.0), random crop, flips, 90-degree rotation, colour jitter.
       Images use bilinear interpolation and masks nearest-neighbour (Albumentations default).
    """
    return A.Compose([
        A.RandomScale(scale_limit=(-0.5, 1.0), p=1.0),  # factor sampled from [0.5, 2.0]
        A.RandomCrop(height=img_size, width=img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=1.0),  
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2, p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(pad_divisor: int = 32) -> A.Compose:
    """Normalize, then zero-pad (centred) to the nearest multiple of pad_divisor. No resize.
       The prediction is centre-cropped back to the original size
       before computing metrics.
    """
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        A.PadIfNeeded(
            min_height=None, min_width=None,
            pad_height_divisor=pad_divisor,
            pad_width_divisor=pad_divisor,
            position="center",
            border_mode=cv2.BORDER_CONSTANT,  # explicit: the default differs between Albumentations versions
            value=0,
            mask_value=0,
        ),
        ToTensorV2(),
    ])
