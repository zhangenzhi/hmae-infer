"""
HMAE Inference Script
=====================
Supports:
  1. Single image reconstruction (MAE-style with masking)
  2. Full reconstruction (no masking, encode all patches)
  3. Feature extraction (encoder output only)
  4. Batch inference over a directory

Usage:
  python infer.py --config configs/infer_hmae_vit_b.yaml --image path/to/image.png
  python infer.py --config configs/infer_hmae_vit_b.yaml --image_dir path/to/images/
  python infer.py --config configs/infer_hmae_vit_b.yaml --image path/to/image.png --mode features
"""

import os
import sys
import yaml
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.amp import autocast
import matplotlib.pyplot as plt

from model import create_model
from engine.hmae import HierarchicalMaskedAutoEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_model(config, device):
    """Load HMAE model from checkpoint."""
    model_cfg = config["model"]
    model = create_model(
        model_type=model_cfg["model_type"],
        img_size=model_cfg["img_size"],
        patch_size=model_cfg["patch_size"],
        in_channels=model_cfg.get("in_channels", 1),
        mask_ratio=model_cfg.get("mask_ratio", 0.5),
        norm_pix_loss=model_cfg.get("norm_pix_loss", True),
    )

    ckpt_path = config["inference"]["checkpoint_path"]
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        # Handle compiled model keys (remove _orig_mod. prefix)
        cleaned = {}
        for k, v in state_dict.items():
            new_key = k.replace("_orig_mod.", "")
            cleaned[new_key] = v
        model.load_state_dict(cleaned, strict=False)
        epoch = checkpoint.get("epoch", "unknown")
        logger.info(f"Loaded checkpoint from {ckpt_path} (epoch {epoch})")
    else:
        logger.warning(f"No checkpoint at {ckpt_path}, using random weights.")

    model = model.to(device).eval()
    return model


def preprocess_image(image_path, img_size=1024, in_channels=1, fixed_length=1024, patch_size=32):
    """Load and preprocess a single image through the HMAE quadtree engine."""
    if in_channels == 1:
        full_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    else:
        full_image = cv2.imread(image_path, cv2.IMREAD_COLOR)

    if full_image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if full_image.shape[0] != img_size or full_image.shape[1] != img_size:
        full_image = cv2.resize(full_image, (img_size, img_size))

    # Edge detection for quadtree
    if in_channels == 1:
        gray = full_image
    else:
        gray = cv2.cvtColor(full_image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 100)

    # Quadtree decomposition
    engine = HierarchicalMaskedAutoEncoder(fixed_length=fixed_length, patch_size=patch_size)
    if in_channels == 1:
        img_np = full_image[..., np.newaxis]
    else:
        img_np = full_image

    patches, coords, depths = engine.process_single(img_np, edges)

    # Store original for visualization
    if in_channels == 1:
        original = torch.from_numpy(full_image).float().unsqueeze(0) / 255.0
    else:
        original = torch.from_numpy(cv2.cvtColor(full_image, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1) / 255.0

    return {
        "patches": patches.unsqueeze(0),       # [1, L, C, P, P]
        "coords": coords.unsqueeze(0),         # [1, L, 4]
        "depths": depths.unsqueeze(0),          # [1, L]
        "original_image": original.unsqueeze(0),  # [1, C, H, W]
    }


@torch.no_grad()
def infer_reconstruct(model, data, device, config, use_bf16=True):
    """Run full reconstruction (encode all, decode all)."""
    patches = data["patches"].to(device)
    coords = data["coords"].to(device)
    depths = data["depths"].to(device)

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    with autocast(device_type=device.type, dtype=dtype, enabled=(device.type != "cpu" or not use_bf16)):
        pred = model.reconstruct(patches, coords, depths)

    return pred.float().cpu()


@torch.no_grad()
def infer_mae(model, data, device, config, use_bf16=True):
    """Run MAE-style inference with masking (for visualizing reconstruction quality)."""
    patches = data["patches"].to(device)
    coords = data["coords"].to(device)
    depths = data["depths"].to(device)

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    with autocast(device_type=device.type, dtype=dtype, enabled=(device.type != "cpu" or not use_bf16)):
        loss, pred, mask = model(patches, coords, depths)

    return pred.float().cpu(), mask.float().cpu(), loss.item()


@torch.no_grad()
def infer_features(model, data, device, config, use_bf16=True):
    """Extract encoder features (CLS + patch tokens)."""
    patches = data["patches"].to(device)
    coords = data["coords"].to(device)
    depths = data["depths"].to(device)

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    with autocast(device_type=device.type, dtype=dtype, enabled=(device.type != "cpu" or not use_bf16)):
        features = model.encode(patches, coords, depths)

    return features.float().cpu()


def visualize_reconstruction(data, pred, output_path, config, mask=None, loss=None):
    """Render original, quadtree grid, and reconstruction side by side."""
    img_size = config["model"]["img_size"]
    norm_pix_loss = config["model"].get("norm_pix_loss", True)
    in_channels = config["model"].get("in_channels", 1)
    patch_size = config["model"]["patch_size"]

    target_patches = data["patches"][0].cpu().float()   # [L, C, P, P]
    coords = data["coords"][0].cpu().numpy().astype(int)  # [L, 4]
    recon_flat = pred[0].cpu().float()                   # [L, patch_dim]

    if in_channels == 1:
        canvas_orig = np.zeros((img_size, img_size), dtype=np.float32)
        canvas_recon = np.zeros((img_size, img_size), dtype=np.float32)
        canvas_qdt = np.zeros((img_size, img_size), dtype=np.float32)
        cmap = "gray"
    else:
        canvas_orig = np.zeros((img_size, img_size, 3), dtype=np.float32)
        canvas_recon = np.zeros((img_size, img_size, 3), dtype=np.float32)
        canvas_qdt = np.zeros((img_size, img_size, 3), dtype=np.float32)
        cmap = None

    mask_np = mask[0].cpu().numpy() if mask is not None else None
    L = target_patches.shape[0]

    for i in range(L):
        x1, x2, y1, y2 = coords[i]
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue

        # Original patch
        t_patch = target_patches[i].permute(1, 2, 0).numpy()
        if in_channels == 1:
            t_patch = t_patch.squeeze()
        resized_t = cv2.resize(t_patch, (w, h), interpolation=cv2.INTER_NEAREST)

        is_masked = mask_np is not None and mask_np[i] == 1

        if in_channels == 1:
            canvas_orig[y1:y2, x1:x2] = resized_t
            if is_masked:
                canvas_qdt[y1:y2, x1:x2] = 0.3  # masked region shown as dark gray
            else:
                canvas_qdt[y1:y2, x1:x2] = resized_t
            cv2.rectangle(canvas_qdt, (x1, y1), (x2, y2), 1.0, 1)
        else:
            canvas_orig[y1:y2, x1:x2] = resized_t
            if is_masked:
                canvas_qdt[y1:y2, x1:x2] = 0.3
            else:
                canvas_qdt[y1:y2, x1:x2] = resized_t
            cv2.rectangle(canvas_qdt, (x1, y1), (x2, y2), (1.0, 1.0, 1.0), 1)

        # Reconstruction
        show_recon = True
        if mask_np is not None and mask_np[i] == 0:
            # Visible patch - show original
            if in_channels == 1:
                canvas_recon[y1:y2, x1:x2] = resized_t
            else:
                canvas_recon[y1:y2, x1:x2] = resized_t
            show_recon = False

        if show_recon:
            r_patch = recon_flat[i].view(in_channels, patch_size, patch_size).permute(1, 2, 0).numpy()
            if in_channels == 1:
                r_patch = r_patch.squeeze()

            if norm_pix_loss:
                if in_channels == 1:
                    mean, std = t_patch.mean(), t_patch.std()
                else:
                    mean = t_patch.mean(axis=(0, 1))
                    std = t_patch.std(axis=(0, 1))
                r_patch = r_patch * (std + 1e-6) + mean

            r_patch = np.clip(r_patch, 0, 1)
            resized_r = cv2.resize(r_patch, (w, h), interpolation=cv2.INTER_NEAREST)
            if in_channels == 1:
                canvas_recon[y1:y2, x1:x2] = resized_r
            else:
                canvas_recon[y1:y2, x1:x2] = resized_r

    # Plot
    ncols = 3
    titles = ["Original", "Quadtree Grid", "Reconstruction"]
    canvases = [canvas_orig, canvas_qdt, canvas_recon]

    fig, axes = plt.subplots(1, ncols, figsize=(8 * ncols, 8))
    title_str = "HMAE Inference"
    if loss is not None:
        title_str += f" | Loss: {loss:.6f}"
    fig.suptitle(title_str, fontsize=14)

    for ax, canvas, title in zip(axes, canvases, titles):
        if in_channels == 1:
            ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(canvas)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved visualization: {output_path}")


def run_inference(config, args):
    """Main inference entry point."""
    device_str = config["inference"].get("device", "cuda")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)
    logger.info(f"Using device: {device}")

    use_bf16 = config["inference"].get("use_bf16", True)
    if device.type == "cpu":
        use_bf16 = False

    model = load_model(config, device)
    model_cfg = config["model"]
    output_dir = config["output"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    mode = args.mode  # "reconstruct", "mae", "features"

    # Collect image paths
    image_paths = []
    if args.image:
        image_paths = [args.image]
    elif args.image_dir:
        exts = config["input"].get("img_extensions", [".png", ".jpg"])
        for ext in exts:
            image_paths.extend(sorted(Path(args.image_dir).rglob(f"*{ext}")))
        image_paths = [str(p) for p in image_paths]
    elif config["input"].get("image_path"):
        image_paths = [config["input"]["image_path"]]
    elif config["input"].get("image_dir"):
        exts = config["input"].get("img_extensions", [".png", ".jpg"])
        for ext in exts:
            image_paths.extend(sorted(Path(config["input"]["image_dir"]).rglob(f"*{ext}")))
        image_paths = [str(p) for p in image_paths]

    if not image_paths:
        logger.error("No input images specified. Use --image or --image_dir.")
        return

    logger.info(f"Processing {len(image_paths)} image(s) in '{mode}' mode")

    for idx, img_path in enumerate(image_paths):
        logger.info(f"[{idx+1}/{len(image_paths)}] {img_path}")

        data = preprocess_image(
            img_path,
            img_size=model_cfg["img_size"],
            in_channels=model_cfg.get("in_channels", 1),
            fixed_length=model_cfg.get("fixed_length", 1024),
            patch_size=model_cfg["patch_size"],
        )

        stem = Path(img_path).stem

        if mode == "reconstruct":
            pred = infer_reconstruct(model, data, device, config, use_bf16)
            if config["output"].get("save_reconstruction", True):
                out_path = os.path.join(output_dir, f"{stem}_recon.png")
                visualize_reconstruction(data, pred, out_path, config)

        elif mode == "mae":
            pred, mask, loss = infer_mae(model, data, device, config, use_bf16)
            logger.info(f"  MAE loss: {loss:.6f}")
            if config["output"].get("save_reconstruction", True):
                out_path = os.path.join(output_dir, f"{stem}_mae.png")
                visualize_reconstruction(data, pred, out_path, config, mask=mask, loss=loss)

        elif mode == "features":
            features = infer_features(model, data, device, config, use_bf16)
            cls_token = features[:, 0, :]
            patch_tokens = features[:, 1:, :]
            logger.info(f"  CLS token: {cls_token.shape}, Patch tokens: {patch_tokens.shape}")
            if config["output"].get("save_features", False):
                feat_path = os.path.join(output_dir, f"{stem}_features.pt")
                torch.save({"cls": cls_token, "patches": patch_tokens, "coords": data["coords"]}, feat_path)
                logger.info(f"  Saved features: {feat_path}")

        else:
            logger.error(f"Unknown mode: {mode}")
            return


def main():
    parser = argparse.ArgumentParser(description="HMAE Model Inference")
    parser.add_argument("--config", type=str, default="configs/infer_hmae_vit_b.yaml", help="Path to YAML config")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image")
    parser.add_argument("--image_dir", type=str, default=None, help="Directory of images for batch inference")
    parser.add_argument("--checkpoint", type=str, default=None, help="Override checkpoint path")
    parser.add_argument("--mode", type=str, default="reconstruct", choices=["reconstruct", "mae", "features"],
                        help="Inference mode: reconstruct (full), mae (with masking), features (encoder only)")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu/mps)")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output directory")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # CLI overrides
    if args.checkpoint:
        config["inference"]["checkpoint_path"] = args.checkpoint
    if args.device:
        config["inference"]["device"] = args.device
    if args.output_dir:
        config["output"]["output_dir"] = args.output_dir

    run_inference(config, args)


if __name__ == "__main__":
    main()
