# Text-Conditioned Segmentation for Drywall QA

Binary mask prediction from natural-language prompts using fine-tuned **CLIPSeg**.

---

## Goal

Given an image and a text prompt, produce a single-channel binary mask (values `{0, 255}`) for:

| Prompt | Task |
|---|---|
| `"segment crack"` | Crack detection (Dataset 2) |
| `"segment taping area"` | Drywall joint/tape detection (Dataset 1) |

---

## Approach & Model

**Model:** [CLIPSeg (CIDAS/clipseg-rd64-refined)](https://huggingface.co/CIDAS/clipseg-rd64-refined)

CLIPSeg extends CLIP with a lightweight transformer decoder that conditions on text embeddings to produce dense segmentation maps. It was chosen because:
- Handles arbitrary text prompts out-of-the-box (zero-shot capable)
- Small footprint (~400 MB fp32)
- Fine-tunable end-to-end on custom datasets

**Loss:** DiceBCE (BCE + Dice) — handles class imbalance common in segmentation.

**Augmentations:** Horizontal flip, brightness/contrast jitter, shift-scale-rotate.

**Seed:** `42` (fixed in all scripts via `set_seed(42)`).

---

## Datasets

| Dataset | Roboflow Link | Prompt Pool |
|---|---|---|
| Drywall-Join-Detect | [link](https://universe.roboflow.com/objectdetect-pu6rn/drywall-join-detect) | "segment taping area", "segment joint tape", "segment drywall seam", "highlight taping area" |
| Cracks | [link](https://universe.roboflow.com/fyp-ny1jt/cracks-3ii36) | "segment crack", "segment wall crack", "segment surface crack", "highlight crack" |

Format downloaded: **COCO Segmentation** (polygon annotations → binary masks).

### Data Split Counts

*(Fill in after downloading — run `python data/prepare_dataset.py` to print counts)*

| Split | Cracks | Drywall | Total |
|---|---|---|---|
| Train | — | — | — |
| Val | — | — | — |
| Test | — | — | — |

---

## Setup

```bash
pip install -r requirements.txt
```

### 1. Download Datasets

```bash
python data/download_datasets.py --api_key YOUR_ROBOFLOW_API_KEY
```

### 2. Train

```bash
python train.py \
  --data_dir data \
  --epochs 20 \
  --batch_size 8 \
  --lr 5e-5 \
  --image_size 352 \
  --seed 42
```

Checkpoints saved to `checkpoints/best_model.pt` (best val mIoU).

### 3. Evaluate

```bash
python evaluate.py \
  --data_dir data \
  --ckpt checkpoints/best_model.pt \
  --out_dir outputs/masks
```

Prints per-prompt mIoU, Dice, and avg inference time. Saves masks to `outputs/masks/`.

### 4. Visualize

```bash
python visualize.py \
  --data_dir data \
  --ckpt checkpoints/best_model.pt \
  --n 4 \
  --out_dir outputs/visuals
```

Saves `outputs/visuals/examples_crack.png` and `outputs/visuals/examples_taping.png`.

### 5. Single-Image Inference

```bash
python infer.py \
  --image path/to/image.jpg \
  --prompt "segment crack" \
  --ckpt checkpoints/best_model.pt \
  --show
```

---

## Output Mask Format

- Single-channel PNG, same spatial size as source image
- Pixel values: `0` (background) or `255` (foreground)
- Filename: `{image_id}__{prompt_slug}.png`
  - e.g. `123__segment_crack.png`, `456__segment_taping_area.png`

---

## Metrics

*(Fill in after evaluation)*

| Prompt | mIoU | Dice | Avg Infer (s) |
|---|---|---|---|
| segment crack | — | — | — |
| segment taping area | — | — | — |

---

## Visual Examples

*(After running `visualize.py`, embed images here)*

`outputs/visuals/examples_crack.png` — 4 rows of Original | GT | Predicted for cracks.

`outputs/visuals/examples_taping.png` — 4 rows of Original | GT | Predicted for taping.

---

## Runtime & Footprint

| Metric | Value |
|---|---|
| Model | CLIPSeg (clipseg-rd64-refined) |
| Model size | ~400 MB (fp32) |
| Train time | *(fill after training)* |
| Avg inference / image | *(fill after evaluate.py)* |
| GPU | *(fill your hardware)* |

---

## Failure Notes

- **Thin cracks** with low contrast may be missed (model resolution 352×352 limits fine detail).
- **Overlapping tape seams** can cause over-segmentation.
- **Lighting variation** in drywall images occasionally confuses the model with shadows.

---

## Project Structure

```
origin/
├── data/
│   ├── download_datasets.py   # Roboflow download
│   ├── prepare_dataset.py     # PyTorch Dataset + DataLoaders
│   ├── cracks/                # Downloaded dataset 2
│   └── drywall/               # Downloaded dataset 1
├── checkpoints/
│   └── best_model.pt          # Best checkpoint (val mIoU)
├── outputs/
│   ├── masks/                 # Prediction PNGs
│   └── visuals/               # Report figures
├── train.py                   # Fine-tuning loop
├── evaluate.py                # Metrics + mask saving
├── infer.py                   # Single-image inference
├── visualize.py               # Report visuals
├── requirements.txt
└── README.md
```

---

## Reproducibility

All scripts accept `--seed` (default `42`). Seeds are applied to Python `random`, NumPy, and PyTorch (including CUDA) via `set_seed()` in `train.py`.
