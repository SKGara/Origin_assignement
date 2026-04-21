"""
Fine-tune CLIPSeg for text-conditioned binary segmentation.

Usage:
    python train.py --data_dir data --epochs 20 --batch_size 8

Seeds are fixed for reproducibility (default seed=42).
"""

import os
# Fix SSL_CERT_FILE pointing to a non-existent path (conda env conflict)
os.environ.pop("SSL_CERT_FILE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation

from data.prepare_dataset import build_dataloaders


# ── Reproducibility ───────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Loss ──────────────────────────────────────────────────────────────────────
class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(-2, -1))
        dice_loss = 1 - (2 * intersection + self.smooth) / (
            probs.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1)) + self.smooth
        )
        return bce_loss + dice_loss.mean()


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(preds_bin, targets):
    """preds_bin, targets: bool tensors (B, H, W)"""
    intersection = (preds_bin & targets).float().sum(dim=(-2, -1))
    union        = (preds_bin | targets).float().sum(dim=(-2, -1))
    iou  = ((intersection + 1e-6) / (union + 1e-6)).mean().item()
    dice = ((2 * intersection + 1e-6) /
            (preds_bin.float().sum(dim=(-2, -1)) +
             targets.float().sum(dim=(-2, -1)) + 1e-6)).mean().item()
    return iou, dice


# ── CLIPSeg wrapper ───────────────────────────────────────────────────────────
class CLIPSegWrapper(nn.Module):
    """
    Wraps HuggingFace CLIPSegForImageSegmentation.
    Forward: returns upsampled logits (B, H, W).
    """

    def __init__(self, model_name="CIDAS/clipseg-rd64-refined"):
        super().__init__()
        self.model = CLIPSegForImageSegmentation.from_pretrained(model_name)

    def forward(self, pixel_values, input_ids, attention_mask):
        out = self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # out.logits shape: (B, 1, h, w) or (B, h, w)
        logits = out.logits
        if logits.dim() == 4:
            logits = logits.squeeze(1)
        # Upsample to input resolution
        logits = nn.functional.interpolate(
            logits.unsqueeze(1),
            size=(pixel_values.shape[-2], pixel_values.shape[-1]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        return logits


# ── Training loop ─────────────────────────────────────────────────────────────
def train_one_epoch(model, processor, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for images, masks, prompts, _ in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)   # (B, 3, H, W)  already normalised
        masks  = masks.to(device)    # (B, H, W)

        # CLIPSeg processor expects PIL images; we pass raw tensors via
        # pixel_values directly and only use the processor for text.
        text_enc = processor(
            text=list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        logits = model(
            pixel_values=images,
            input_ids=text_enc["input_ids"],
            attention_mask=text_enc["attention_mask"],
        )

        loss = criterion(logits, masks)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, processor, loader, criterion, device):
    model.eval()
    total_loss, total_iou, total_dice, n = 0.0, 0.0, 0.0, 0
    for images, masks, prompts, _ in tqdm(loader, desc="Val  ", leave=False):
        images = images.to(device)
        masks  = masks.to(device)

        text_enc = processor(
            text=list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        logits = model(
            pixel_values=images,
            input_ids=text_enc["input_ids"],
            attention_mask=text_enc["attention_mask"],
        )

        loss = criterion(logits, masks)
        preds_bin = (torch.sigmoid(logits) > 0.5)
        iou, dice = compute_metrics(preds_bin, masks.bool())

        total_loss += loss.item()
        total_iou  += iou
        total_dice += dice
        n += 1

    return total_loss / n, total_iou / n, total_dice / n


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    default="data")
    parser.add_argument("--epochs",      type=int,   default=20)
    parser.add_argument("--batch_size",  type=int,   default=8)
    parser.add_argument("--lr",          type=float, default=5e-5)
    parser.add_argument("--image_size",  type=int,   default=352)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--ckpt_dir",    default="checkpoints")
    parser.add_argument("--num_workers", type=int,   default=2)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Seed: {args.seed}")

    train_loader, val_loader, _ = build_dataloaders(
        args.data_dir, args.image_size, args.batch_size, args.num_workers, args.seed
    )

    processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    model     = CLIPSegWrapper().to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = DiceBCELoss()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_iou = 0.0
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, processor, train_loader, optimizer, criterion, device
        )
        val_loss, val_iou, val_dice = evaluate(
            model, processor, val_loader, criterion, device
        )
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val mIoU: {val_iou:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_iou > best_iou:
            best_iou = val_iou
            ckpt_path = os.path.join(args.ckpt_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ✓ Saved best model (mIoU={best_iou:.4f}) → {ckpt_path}")

    total_time = time.time() - train_start
    print(f"\nTraining complete in {total_time/60:.1f} min | Best Val mIoU: {best_iou:.4f}")


if __name__ == "__main__":
    main()
