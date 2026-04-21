"""
Evaluate the fine-tuned CLIPSeg model on the test split.
Saves prediction masks as PNG (single-channel, values {0,255}).
Filename format: {image_id}__{prompt_slug}.png

Usage:
    python evaluate.py --data_dir data --ckpt checkpoints/best_model.pt
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPSegProcessor

from data.prepare_dataset import (
    CRACK_PROMPTS, TAPING_PROMPTS, CRACKS_DIR, DRYWALL_DIR, SegmentationDataset
)
from train import CLIPSegWrapper, set_seed, compute_metrics


CANONICAL_PROMPTS = {
    "crack":   "segment crack",
    "taping":  "segment taping area",
}


def slug(prompt: str) -> str:
    return prompt.replace(" ", "_")


@torch.no_grad()
def run_evaluation(model, processor, dataset, prompt_label, device, out_dir):
    model.eval()
    total_iou, total_dice, n = 0.0, 0.0, 0
    inference_times = []

    for images, masks, _, img_ids in tqdm(
        torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False),
        desc=f"Eval [{prompt_label}]",
    ):
        images = images.to(device)
        masks  = masks.to(device)
        prompt = CANONICAL_PROMPTS[prompt_label]

        text_enc = processor(
            text=[prompt],
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        t0 = time.time()
        logits = model(
            pixel_values=images,
            input_ids=text_enc["input_ids"],
            attention_mask=text_enc["attention_mask"],
        )
        inference_times.append(time.time() - t0)

        pred_bin = (torch.sigmoid(logits) > 0.5)
        iou, dice = compute_metrics(pred_bin, masks.bool())
        total_iou  += iou
        total_dice += dice
        n += 1

        # Save mask PNG
        mask_np = (pred_bin[0].cpu().numpy() * 255).astype(np.uint8)
        img_id  = img_ids[0].item() if torch.is_tensor(img_ids[0]) else img_ids[0]
        fname   = f"{img_id}__{slug(prompt)}.png"
        Image.fromarray(mask_np, mode="L").save(os.path.join(out_dir, fname))

    mean_iou  = total_iou  / n
    mean_dice = total_dice / n
    avg_infer = sum(inference_times) / len(inference_times)
    return mean_iou, mean_dice, avg_infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data")
    parser.add_argument("--ckpt",       default="checkpoints/best_model.pt")
    parser.add_argument("--image_size", type=int, default=352)
    parser.add_argument("--out_dir",    default="outputs/masks")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    model     = CLIPSegWrapper().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    print(f"Loaded checkpoint: {args.ckpt}")

    # Model size
    param_mb = sum(p.numel() for p in model.parameters()) * 4 / 1e6
    print(f"Model size: {param_mb:.1f} MB (fp32 params)")

    results = {}

    # Evaluate cracks
    crack_ds = SegmentationDataset(
        os.path.join(args.data_dir, CRACKS_DIR), "test",
        CRACK_PROMPTS, image_size=args.image_size, seed=args.seed,
    )
    iou, dice, avg_t = run_evaluation(
        model, processor, crack_ds, "crack", device, args.out_dir
    )
    results["crack"] = {"mIoU": iou, "Dice": dice, "avg_infer_s": avg_t}

    # Evaluate taping
    drywall_ds = SegmentationDataset(
        os.path.join(args.data_dir, DRYWALL_DIR), "test",
        TAPING_PROMPTS, image_size=args.image_size, seed=args.seed,
    )
    iou, dice, avg_t = run_evaluation(
        model, processor, drywall_ds, "taping", device, args.out_dir
    )
    results["taping"] = {"mIoU": iou, "Dice": dice, "avg_infer_s": avg_t}

    # Print summary table
    print("\n" + "=" * 55)
    print(f"{'Prompt':<20} {'mIoU':>8} {'Dice':>8} {'Infer(s)':>10}")
    print("-" * 55)
    for label, m in results.items():
        print(
            f"{CANONICAL_PROMPTS[label]:<20} "
            f"{m['mIoU']:>8.4f} "
            f"{m['Dice']:>8.4f} "
            f"{m['avg_infer_s']:>10.3f}"
        )
    print("=" * 55)
    print(f"Masks saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
