"""
Single-image inference with the fine-tuned CLIPSeg model.

Usage:
    python infer.py --image path/to/image.jpg --prompt "segment crack"
    python infer.py --image path/to/image.jpg --prompt "segment taping area" --show
"""

import argparse
import os
import time

import numpy as np
import torch
from PIL import Image
from transformers import CLIPSegProcessor

from train import CLIPSegWrapper, set_seed


def infer(image_path: str, prompt: str, ckpt: str, image_size: int,
          out_dir: str, device: torch.device) -> str:
    processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    model     = CLIPSegWrapper().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    orig = Image.open(image_path).convert("RGB")
    orig_w, orig_h = orig.size

    # Preprocess image to tensor
    import torchvision.transforms.functional as TF
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    img_np = np.array(orig)
    img_t  = transform(image=img_np)["image"].unsqueeze(0).to(device)

    text_enc = processor(
        text=[prompt], return_tensors="pt", padding=True, truncation=True
    ).to(device)

    t0 = time.time()
    with torch.no_grad():
        logits = model(
            pixel_values=img_t,
            input_ids=text_enc["input_ids"],
            attention_mask=text_enc["attention_mask"],
        )
    elapsed = time.time() - t0

    # Upsample back to original resolution
    logits_orig = torch.nn.functional.interpolate(
        logits.unsqueeze(1), size=(orig_h, orig_w),
        mode="bilinear", align_corners=False,
    ).squeeze()

    mask_bin = (torch.sigmoid(logits_orig) > 0.5).cpu().numpy().astype(np.uint8) * 255

    os.makedirs(out_dir, exist_ok=True)
    img_id   = os.path.splitext(os.path.basename(image_path))[0]
    slug     = prompt.replace(" ", "_")
    out_path = os.path.join(out_dir, f"{img_id}__{slug}.png")
    Image.fromarray(mask_bin, mode="L").save(out_path)

    print(f"Prompt : {prompt}")
    print(f"Mask   : {out_path}")
    print(f"Infer  : {elapsed*1000:.1f} ms")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",      required=True)
    parser.add_argument("--prompt",     required=True,
                        help='e.g. "segment crack" or "segment taping area"')
    parser.add_argument("--ckpt",       default="checkpoints/best_model.pt")
    parser.add_argument("--image_size", type=int, default=352)
    parser.add_argument("--out_dir",    default="outputs/masks")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--show",       action="store_true",
                        help="Display overlay using matplotlib")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_path = infer(
        args.image, args.prompt, args.ckpt,
        args.image_size, args.out_dir, device,
    )

    if args.show:
        import matplotlib.pyplot as plt
        orig = np.array(Image.open(args.image).convert("RGB"))
        mask = np.array(Image.open(out_path).convert("L"))
        overlay = orig.copy()
        overlay[mask > 127] = [255, 0, 0]   # red highlight

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(orig);    axes[0].set_title("Original");   axes[0].axis("off")
        axes[1].imshow(mask, cmap="gray"); axes[1].set_title("Mask"); axes[1].axis("off")
        axes[2].imshow(overlay); axes[2].set_title("Overlay");    axes[2].axis("off")
        plt.suptitle(args.prompt)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
