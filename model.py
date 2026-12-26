"""SegFormer models for building segmentation.

Two decoder variants:
  - "mlp": the standard SegFormer all-MLP decode head
  - "pixelshuffle": replaces the final 4x bilinear upsampling
    with a PixelShuffle (sub-pixel convolution) layer
"""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import SegformerModel
import segmentation_models_pytorch as smp


class SegFormerDecoder(nn.Module):
    """All-MLP decode head with selectable final upsampling.

    Takes the 4 multi-scale hidden states from the SegFormer encoder,
    projects each to a common channel dimension C, upsamples to the
    resolution of the largest feature map (1/4 of the input), concatenates,
    fuses with a 1x1 conv, and produces the final prediction at full
    input resolution.
    """

    def __init__(
        self,
        C: int,
        encoder_channels: Sequence[int],
        num_classes: int,
        decoder_type: str = "mlp",
        dropout: float = 0.1,
        upscale_factor: int = 4,
    ):
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError(f"Expected 4 encoder channel sizes, got {len(encoder_channels)}")
        C1, C2, C3, C4 = encoder_channels

        self.fc1 = nn.Linear(C1, C)
        self.fc2 = nn.Linear(C2, C)
        self.fc3 = nn.Linear(C3, C)
        self.fc4 = nn.Linear(C4, C)

        self.M = nn.Conv2d(4 * C, C, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(C)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout2d(dropout)

        if decoder_type == "pixelshuffle":
            self.linear_pred = nn.Conv2d(C, upscale_factor ** 2 * num_classes, kernel_size=1)
            self.final = nn.PixelShuffle(upscale_factor)
        elif decoder_type == "mlp":
            self.linear_pred = nn.Conv2d(C, num_classes, kernel_size=1)
            self.final = nn.Upsample(scale_factor=upscale_factor, mode="bilinear", align_corners=False)
        else:
            raise ValueError(f"Unknown decoder type: {decoder_type!r} (expected 'mlp' or 'pixelshuffle')")

    def forward(self, b1, b2, b3, b4):
        H4, W4 = b1.shape[-2:]

        features = []
        for layer, b in zip([self.fc1, self.fc2, self.fc3, self.fc4], [b1, b2, b3, b4]):
            W = b.shape[-1]
            output = layer(rearrange(b, "B C H W -> B (H W) C"))
            output = rearrange(output, "B (H W) C -> B C H W", W=W)
            features.append(output)

        f1, f2, f3, f4 = features
        f2 = F.interpolate(f2, size=(H4, W4), mode="bilinear", align_corners=False)
        f3 = F.interpolate(f3, size=(H4, W4), mode="bilinear", align_corners=False)
        f4 = F.interpolate(f4, size=(H4, W4), mode="bilinear", align_corners=False)

        f = torch.cat([f1, f2, f3, f4], dim=1)
        M = self.dropout(self.relu(self.bn(self.M(f))))
        M = self.linear_pred(M)
        return self.final(M)


class SegFormerSegmentation(nn.Module):
    """SegFormer model.

    Usage:
        model = SegFormerSegmentation(encoder="nvidia/mit-b3", decoder="mlp")
        logits = model(images)  # (B, 1, H, W)
    """

    def __init__(
        self,
        encoder: str = "nvidia/mit-b3",
        encoder_channels: Sequence[int] = (64, 128, 320, 512),
        decoder: str = "mlp",
        decoder_channels: int = 768,
        decoder_dropout: float = 0.1,
        num_classes: int = 1,
    ):
        super().__init__()
        self.encoder = SegformerModel.from_pretrained(encoder)
        self.decoder = SegFormerDecoder(
            C=decoder_channels,
            encoder_channels=encoder_channels,
            num_classes=num_classes,
            decoder_type=decoder,
            dropout=decoder_dropout,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden_states = self.encoder(pixel_values, output_hidden_states=True)["hidden_states"]
        return self.decoder(*hidden_states)


def build_model(cfg: dict) -> nn.Module:
    """Create a model from a config dict."""
    m = cfg["model"]
    arch = m.get("arch", "segformer")
    if arch == "segformer":
        return SegFormerSegmentation(
            encoder=m["encoder"],
            encoder_channels=m["encoder_channels"],
            decoder=m["decoder"],
            decoder_channels=m["decoder_channels"],
            decoder_dropout=m.get("decoder_dropout", 0.1),
            num_classes=m["num_classes"],
        )
    elif arch == "unet":
        return smp.Unet(
            encoder_name="resnet50",
            encoder_weights=None,
            activation=None,
            classes=1
        )
    else:  # arch="deeplabv3plus"
        return smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights=None,
            activation=None,
            classes=1
        )
