"""
Generate visual examples (original | GT mask | predicted mask) for the report.
Saves a grid of N examples per prompt to outputs/visuals/.

Usage:
    python visualize.py --data_dir data --ckpt checkpoints/best_model.pt --n 4
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import CLIPSegProcessor

from data.prepare_dataset import (
    CRACK_PROMPTS, TAPING_PROMPTS, CRACKS_DIR, DRYWALL_DIR, SegmentationDataset
)
from train import CLIPSegWrapper, set_seed


CANONICAL = {
    "crack":  "segment crack",
    "taping": "segment taping area",
}

DENORM_MEAN = np.array([0.485, 0.456, 0.406])
DENORM_STD  = np.array([0.229, 0.224, 0.225])


def denorm(t):
    img = t.permute(1, 2, 0).cpu().numpy()
    return np.clip(img * DENORM_STD + DENORM_MEAN, 0, 1)


@torch.no_grad()
def visualize(model, processor, dataset, prompt_label, device, out_dir, n=4):
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    axes[0, 0].set_title("Original",  fontsize=11)
    axes[0, 1].set_title("GT Mask",   fontsize=11)
    axes[0, 2].set_title("Predicted", fontsize=11)

    prompt = CANONICAL[prompt_label]

    for row, (images, masks, _, _) in enumerate(loader):
        if row >= n:
            break
        images = images.to(device)
        text_enc = processor(
            text=[prompt], return_tensors="pt", padding=True, truncation=True
        ).to(device)

        logits   = model(pixel_values=images,
                         input_ids=text_enc["input_ids"],
                         attention_mask=text_enc["attention_mask"])
        pred_bin = (torch.sigmoid(logits[0]) > 0.5).cpu().numpy()

        axes[row, 0].imshow(denorm(images[0]))
        axes[row, 1].imshow(masks[0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(pred_bin, cmap="gray", vmin=0, vmax=1)
        for ax in axes[row]:
            ax.axis("off")

    plt.suptitle(f'Prompt: "{prompt}"', fontsize=12, y=1.01)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"examples_{prompt_label}.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=120)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data")
    parser.add_argument("--ckpt",       default="checkpoints/best_model.pt")
    parser.add_argument("--image_size", type=int, default=352)
    parser.add_argument("--out_dir",    default="outputs/visuals")
    parser.add_argument("--n",          type=int, default=4)
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    model     = CLIPSegWrapper().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    crack_ds = SegmentationDataset(
        os.path.join(args.data_dir, CRACKS_DIR), "test",
        CRACK_PROMPTS, image_size=args.image_size, seed=args.seed,
    )
    drywall_ds = SegmentationDataset(
        os.path.join(args.data_dir, DRYWALL_DIR), "test",
        TAPING_PROMPTS, image_size=args.image_size, seed=args.seed,
    )

    visualize(model, processor, crack_ds,   "crack",  device, args.out_dir, args.n)
    visualize(model, processor, drywall_ds, "taping", device, args.out_dir, args.n)


if __name__ == "__main__":
    main()
