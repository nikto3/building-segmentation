# Building Segmentation from Aerial Imagery

Semantic segmentation of buildings in aerial imagery using SegFormer, with a custom decoder variant that replaces the final bilinear upsampling with PixelShuffle (sub-pixel convolution). This is the codebase for my MSc thesis, *"Detekcija objekata od interesa iz aero snimaka"* (Detection of objects of interest from aerial imagery), at the Faculty of Science and Mathematics, University of Montenegro (2026).

The focus of the work is data-centric: the architecture is deliberately kept fixed across all experiments so that differences in results can be attributed to the quality of the training/evaluation masks rather than to the model. The central finding is the existence of an artificial performance ceiling; the same model scores very differently depending only on the quality of the *test* masks.

## Key findings

- The same model, evaluated against masks of different quality, yields very different metrics - noisy test masks artificially understate performance (IoU 0.54 on raw masks; 0.67 on manually re-annotated masks).
- Automatic label cleaning via consensus between two sources (cadastre and OpenStreetMap) does not improve mask quality or model performance; it removes useful signal along with noise.
- Only manual re-annotation improved mask quality; on fully clean data the model reaches ~0.76 IoU, confirming the bottleneck is data quality, not the model.
- Adding a PixelShuffle decoder did not yield a meaningful improvement over the standard MLP head and was therefore not used in the noisy-data experiments.
- On the clean SegFVG benchmark the standard SegFormer-B3 reaches 0.9195 IoU, above the 0.90 reported by the dataset authors (who used a 256-channel decoder instead of the default 768).

## Results

Every number comes from a single training run. Two kinds of metrics are reported:

- **Pixel level** (IoU, precision, recall, F1): TP/FP/FN summed over all pixels of the test split (threshold 0.5), at the original 2000×2000 resolution.
- **Object level** (O. precision, O. recall, O. F1): each connected component of a mask is one object. A predicted object counts as correct if more than 50% of its area lies inside the ground truth (precision); a ground-truth building counts as found if more than 50% of its area is covered by the prediction (recall). Objects are counted over the whole test split. These measure whether a building is detected at all, not how precisely its outline matches.

### SegFVG dataset: standard vs. PixelShuffle decoder

| Model | Decoder channels | IoU | Precision | Recall | F1 |
|---|---|---|---|---|---|
| SegFormer, as reported in the SegFVG paper | 256 | 0.9000 | 0.9550 | 0.9400 | 0.9470 |
| SegFormer-B3, MLP decoder (this repo) | 768 | **0.9195** | 0.9628 | **0.9533** | **0.9580** |
| SegFormer-B3, PixelShuffle decoder (this repo) | 768 | 0.9187 | **0.9660** | 0.9494 | 0.9576 |

Each decoder was trained once. The 0.0008 IoU difference is too small to be meaningful without repeated runs, so PixelShuffle adds compute without a measurable gain.

### Custom aerial dataset: varying test mask quality

One model (fine-tuned from the SegFVG model on raw cadastre masks: 1115 train / 124 val), evaluated on the same 61 test images against four mask variants. This isolates the effect of test-mask quality; the model is identical across rows.

| Test masks | IoU | Precision | Recall | F1 | O. Precision | O. Recall | O. F1 |
|---|---|---|---|---|---|---|---|
| Raw (cadastre) | 0.5361 | 0.6919 | 0.7041 | 0.6980 | 0.7082 | 0.7057 | 0.7070 |
| Mask-level consensus | 0.4941 | 0.5710 | **0.7858** | 0.6614 | 0.6072 | 0.8368 | 0.7038 |
| Object-level consensus | 0.5287 | 0.6372 | 0.7564 | 0.6917 | 0.6464 | **0.8803** | 0.7454 |
| Manually re-annotated (clean) | **0.6740** | **0.9430** | 0.7025 | **0.8052** | **0.9327** | 0.7169 | **0.8107** |

The jump from 0.5361 to 0.6740 (same model, only cleaner test masks) is the artificial performance ceiling.

### Custom aerial dataset: varying train mask quality

Three models trained on different mask variants, all evaluated on the same clean (re-annotated) 61-image test set.

| Train masks | IoU | Precision | Recall | F1 | O. Precision | O. Recall | O. F1 |
|---|---|---|---|---|---|---|---|
| Raw (cadastre) | **0.6740** | **0.9430** | 0.7025 | **0.8052** | **0.9327** | **0.7169** | **0.8107** |
| Mask-level consensus | 0.6099 | 0.9192 | 0.6444 | 0.7577 | 0.9305 | 0.6135 | 0.7395 |
| Object-level consensus | 0.6554 | 0.8973 | **0.7085** | 0.7918 | 0.9095 | 0.6876 | 0.7832 |

Training on the raw masks beats both automatic consensus methods; the "cleaning" removes useful signal.

### Fully clean data (re-annotated for train, val and test)

The 61 re-annotated tiles split 40 / 10 / 11, fine-tuned from the SegFVG model for 60 epochs (batch size 4, lr 5e-5).

| IoU | Precision | Recall | F1 | O. Precision | O. Recall | O. F1 |
|---|---|---|---|---|---|---|
| 0.7632 | 0.8648 | 0.8665 | 0.8657 | 0.8724 | 0.8195 | 0.8451 |

*Note*: this run uses an 11-image test set and is not directly comparable to the tables above (which use 61 test images). It estimates the achievable ceiling with fully clean data.

## Prediction examples

### SegFVG

*Original SegFormer*<br>
![Predictions on SegFVG](assets/segfvg_pred.png)

*SegFormer + PixelShuffle*<br>
![Predictions on SegFVG, PixelShuffle](assets/segfvg_pred_ps.png)

### Custom aerial dataset

*Same model, varying test mask quality*
![Varying test mask quality](assets/train_1_test_all.png)
*Top to bottom, left to right: raw test mask, mask-level consensus mask, object-level consensus mask, reannotated mask.*<br><br>

*Varying training mask quality, clean test*
![Varying training mask quality](assets/train_all_test_1.png)
*First column: model trained on raw (cadastre) data; second column: model trained on mask-level consensus masks; third column: model trained on object-level consensus masks.*

## PixelShuffle decoder variant

The standard SegFormer decode head fuses multi-scale encoder features with MLPs, then upsamples the result 4× with bilinear interpolation. I experimented with replacing that final upsampling with a PixelShuffle (sub-pixel convolution) layer, which learns the upsampling via a `Conv2d` that expands the channels by $4^2$, followed by `nn.PixelShuffle(4)`.

The decoder is selected by the `decoder` field in the model config (`mlp` or `pixelshuffle`). On SegFVG the PixelShuffle variant reached 0.9187 IoU vs. 0.9195 for the standard head; a single-run difference this small is not meaningful and does not justify the added compute, so the standard decoder was used for all subsequent experiments.

## Training details

- Two-stage transfer learning:
  1. **SegFVG:** SegFormer-B3 encoder pretrained on ImageNet-1K, decoder trained from scratch. The large, clean remote-sensing dataset teaches the model building segmentation in aerial imagery.
  2. **UZN:** every UZN experiment is fine-tuned from the best SegFVG model (`model.init_weights` in the UZN configs), so the model adapts to Montenegrin terrain, buildings and vegetation instead of starting again from ImageNet.
- Dice loss, Adam optimizer, constant learning rate (no scheduler, no weight decay).
- Training on random 256×256 crops (batch size 32, lr 1e-4, 25 epochs, unless noted otherwise); validation and testing on full 2000×2000 tiles with batch size 1.
- The checkpoint with the lowest validation loss is kept as `best.pth` and used for testing.
- Augmentations: random rescale (0.5–2.0), random crop, horizontal/vertical flips, 90° rotations, color jitter.

## Datasets

The datasets themselves are not redistributed here (see `.gitignore`); this section describes their structure.

**SegFVG**: a public, large-scale benchmark of ~15,000 *true orthophoto* aerial tiles (2000×2000 px, 0.1 m/px) covering Friuli-Venezia Giulia (NE Italy), paired with pixel-precise binary building masks. Used to establish a clean baseline (see Rota et al. in Acknowledgments).

**Custom aerial dataset - UZN (cadastre + OpenStreetMap)**: UZN stands for *Uprava za nekretnine*, the Real Estate Administration of Montenegro, which provided the imagery and cadastre masks. 2500 orthophoto aerial tiles (2000×2000 px, 0.2 m/px) over Montenegro, each paired with binary building masks from two independent sources: the official cadastre and the OpenStreetMap platform. These real-world masks carry structural label noise: registration shift, omitted buildings, false annotations, and disagreement between the two sources. Four mask variants are derived from them:

- **Raw**: the original cadastre masks; tiles with empty masks are excluded, leaving 1300 (1115 / 124 / 61).
- **Mask-level consensus**: per-pixel intersection of the two sources, kept only for tiles where their IoU exceeds 0.4 (603 tiles: 482 / 60 / 61).
- **Object-level consensus**: whole cadastre objects kept when more than 50% of their area is covered by the OSM mask (1029 tiles: 871 / 97 / 61).
- **Re-annotated**: the 61 test tiles manually re-annotated pixel-by-pixel in CVAT, used as a clean "gold" set.

The consensus masks were generated offline; the scripts for that step are not part of this repository.

## Setup

```bash
git clone https://github.com/nikto3/building-segmentation.git
cd building-segmentation
pip install -r requirements.txt
```



The thesis experiments were run on the Leonardo supercomputer (CINECA) with NVIDIA A100 64 GB GPUs, submitted as SLURM jobs; training took from ~2 minutes to ~6 hours depending on dataset size. Leonardo's compute nodes have no internet access, so download the encoder beforehand (e.g. `SegformerModel.from_pretrained("nvidia/mit-b3").save_pretrained("pretrained/mit-b3")` on a login node) and set `model.encoder` to that local folder.

### Data layout

Images and masks live in separate subfolders; splits are plain text files listing one filename per line.

```
data/
├── segfvg/
│   ├── images/                   # aerial tiles
│   ├── masks/                    # binary building masks
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
└── uzn/
    ├── images/
    ├── masks_raw/                # original cadastre masks
    ├── masks_mask_consensus/     # mask-level consensus
    ├── masks_object_consensus/   # object-level consensus
    ├── masks_reannotated/        # manually re-annotated (clean)
    ├── train.txt, val.txt        # raw-mask splits (1115 / 124)
    ├── test.txt                  # the 61 test tiles shared by all UZN experiments
    ├── train_mask_consensus.txt, val_mask_consensus.txt       # 482 / 60
    ├── train_object_consensus.txt, val_object_consensus.txt   # 871 / 97
    └── train_reannotated.txt, val_reannotated.txt, test_reannotated.txt  # 40 / 10 / 11
```

Each split file lists just the filename (not the full path):

```
tile_001.tif
tile_002.tif
```

The UZN imagery, masks and split files are not public, so the UZN experiments cannot be rerun from this repository alone. The split file names in the configs document how each experiment was set up. SegFVG is public and can be downloaded from its authors; the experiments use its official train/val/test splits (10748 / 1535 / 3070 tiles).

Masks may be stored as 0/1 or 0/255 (binarized at 128). The mask folder is set by `data.masks` in the config, and the split files by `data.train_split`, `data.val_split` and `data.test_split` (default: `train.txt`, `val.txt`, `test.txt`).

## Quick check (smoke test)

Before touching real data, check that the whole pipeline works. The smoke test generates small synthetic images, trains for 2 epochs (SegFormer-B0 with the PixelShuffle decoder), evaluates (pixel and object metrics), saves predictions, resumes training, fine-tunes from the saved weights, and checks that all expected outputs were written. It fails with a non-zero exit code if any step fails, and deletes its temporary files at the end (use `--keep` to inspect them).

```bash
python smoke_test.py
```

## Training

Each run writes its checkpoints (`best.pth`, `last.pth`), log, a copy of the config and the training curve to `outputs/<config name>/` (override with `--output-dir`).

```bash
# SegFVG: standard MLP decoder / PixelShuffle decoder
python train.py --config configs/segformer_b3_segfvg.yaml
python train.py --config configs/segformer_pixelshuffle_segfvg.yaml

# UZN trained on raw, mask-consensus, object-consensus and re-annotated masks
# (all UZN configs start from the SegFVG model, so train segformer_b3_segfvg.yaml first)
python train.py --config configs/segformer_b3_custom.yaml
python train.py --config configs/segformer_b3_custom_mask_consensus.yaml
python train.py --config configs/segformer_b3_custom_object_consensus.yaml
python train.py --config configs/segformer_b3_custom_reannotated.yaml

# Resume an interrupted run
python train.py --config configs/segformer_b3_segfvg.yaml \
    --resume outputs/segformer_b3_segfvg/checkpoints/last.pth
```

The PixelShuffle variant is the SegFVG config with `decoder: pixelshuffle`; set that field in any config to switch decoders.

## Evaluation

```bash
# Evaluate against the mask folder set in the config
python evaluate.py --config configs/segformer_b3_segfvg.yaml \
    --checkpoint outputs/segformer_b3_segfvg/checkpoints/best.pth

# Same model, four test-mask variants (the "artificial performance ceiling" table)
python evaluate.py --config configs/segformer_b3_custom.yaml \
    --checkpoint outputs/segformer_b3_custom/checkpoints/best.pth \
    --test-masks masks_raw masks_mask_consensus masks_object_consensus masks_reannotated

# Models trained on consensus masks, evaluated on the clean test masks
python evaluate.py --config configs/segformer_b3_custom_mask_consensus.yaml \
    --checkpoint outputs/segformer_b3_custom_mask_consensus/checkpoints/best.pth \
    --test-masks masks_reannotated

# Save prediction visualizations (first 8 test tiles by default, --num-vis to change)
python evaluate.py --config configs/segformer_b3_segfvg.yaml \
    --checkpoint outputs/segformer_b3_segfvg/checkpoints/best.pth --save-preds
```

Pixel-level and object-level metrics are printed and written to `outputs/<config name>/metrics/<mask folder>.csv`; with several `--test-masks` a combined `summary.csv` is written too. Predictions go to `outputs/<config name>/predictions/<mask folder>/`.

## Project structure

```
├── configs/                                   # one YAML per experiment
│   ├── segformer_b3_segfvg.yaml
│   ├── segformer_pixelshuffle_segfvg.yaml
│   ├── segformer_b3_custom.yaml                 # UZN, raw cadastre masks
│   ├── segformer_b3_custom_mask_consensus.yaml
│   ├── segformer_b3_custom_object_consensus.yaml
│   └── segformer_b3_custom_reannotated.yaml     # fully clean 40/10/11 split
├── assets/                                    # figures used in this README
├── model.py                                   # SegFormer encoder + MLP/PixelShuffle decoder
├── dataset.py                                 # Dataset class, dataloader construction
├── transforms.py                              # Training and evaluation augmentations
├── train.py                                   # Training loop
├── evaluate.py                                # Evaluation (one or several mask folders)
├── visualize.py                               # Prediction overlays and training curves
├── utils.py                                   # Pixel/object metrics, checkpointing, seeding, config
├── smoke_test.py                              # End-to-end check on synthetic data
├── requirements.txt
├── LICENSE
└── README.md
```

## License

Code released under the [MIT License](LICENSE). The datasets are not included; SegFVG is distributed by its authors, and the UZN data was provided by the Real Estate Administration of Montenegro and is not public.

## Acknowledgments

- E. Xie et al., [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203), NeurIPS 2021.
- W. Shi et al., [Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network](https://arxiv.org/abs/1609.05158), CVPR 2016 (PixelShuffle).
- C. Rota, F. Piccoli, R. Kumar, G. Ciocca, *A high-resolution large-scale dataset for building segmentation from aerial imagery in northeastern Italy*, Scientific Data, 2025 (SegFVG).
