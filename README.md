# HMAE-Infer

Inference and visualization toolkit for HMAE (Hierarchical Masked Auto-Encoder). An MAE based on adaptive quadtree decomposition, supporting reconstruction, feature extraction, and visualization.

## Project Structure

```
hmae-infer/
├── configs/
│   └── infer_hmae_vit_b.yaml   # Inference config
├── docs/
│   └── architecture.md         # Architecture & file details
├── engine/
│   └── hmae.py                 # Quadtree decomposition engine
├── model/
│   └── hvit.py                 # HMAE-ViT model (Base/Large/XLarge)
├── scripts/
│   └── run_infer.sh            # Quick-start script
├── infer.py                    # Main inference entry point
├── requirements.txt            # Dependencies
└── README.md
```

## Environment Setup

```bash
# Create conda environment
conda create -n gdt python=3.11 -y
conda activate gdt

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

All commands should be run from the `hmae-infer/` directory using the `gdt` conda environment.

### 1. MAE Reconstruction (with masking)

Randomly masks 50% of patches and reconstructs the masked regions. Outputs a side-by-side comparison: Original / Quadtree Grid (with mask) / Reconstruction.

```bash
# Single image
conda run -n gdt python infer.py \
  --config configs/infer_hmae_vit_b.yaml \
  --image /path/to/image.png \
  --checkpoint /path/to/latest_checkpoint.pth \
  --mode mae

# Batch inference (all images in a directory)
conda run -n gdt python infer.py \
  --config configs/infer_hmae_vit_b.yaml \
  --image_dir /path/to/images/ \
  --checkpoint /path/to/latest_checkpoint.pth \
  --mode mae
```

### 2. Full Reconstruction (no masking)

All patches are fed into the encoder then decoder, producing a full reconstruction.

```bash
conda run -n gdt python infer.py \
  --config configs/infer_hmae_vit_b.yaml \
  --image /path/to/image.png \
  --checkpoint /path/to/latest_checkpoint.pth \
  --mode reconstruct
```

### 3. Feature Extraction

Runs only the encoder, outputs CLS token and patch token features saved as `.pt` files for downstream tasks.

```bash
conda run -n gdt python infer.py \
  --config configs/infer_hmae_vit_b.yaml \
  --image /path/to/image.png \
  --checkpoint /path/to/latest_checkpoint.pth \
  --mode features
```

### 4. Using the Quick-Start Script

```bash
# bash scripts/run_infer.sh <image_path_or_dir> [checkpoint_path] [mode]
bash scripts/run_infer.sh /path/to/image.png /path/to/checkpoint.pth mae
bash scripts/run_infer.sh /path/to/images/ /path/to/checkpoint.pth reconstruct
```

## CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--config` | Path to YAML config file | `configs/infer_hmae_vit_b.yaml` |
| `--image` | Path to a single image | - |
| `--image_dir` | Image directory (batch inference) | - |
| `--checkpoint` | Model checkpoint path | Value from config file |
| `--mode` | Inference mode: `reconstruct` / `mae` / `features` | `reconstruct` |
| `--device` | Compute device: `cuda` / `cpu` / `mps` | `cuda` (auto fallback) |
| `--output_dir` | Output directory | `./output` |

## Output Description

| Mode | Output File | Content |
|------|-------------|---------|
| `mae` | `{name}_mae.png` | Side-by-side: Original / QDT Grid + Mask / MAE Reconstruction |
| `reconstruct` | `{name}_recon.png` | Side-by-side: Original / QDT Grid / Full Reconstruction |
| `features` | `{name}_features.pt` | Dict: `cls` (CLS token), `patches` (patch tokens), `coords` |

## Config File Reference

Key parameters in `configs/infer_hmae_vit_b.yaml`:

```yaml
model:
  model_type: "hvit_b"     # Model variant: hvit_b / hvit_l / hvit_xl
  img_size: 1024           # Input image size
  patch_size: 32           # Patch size
  in_channels: 1           # 1=grayscale, 3=RGB
  mask_ratio: 0.5          # MAE masking ratio
  fixed_length: 1024       # Quadtree sequence length
  norm_pix_loss: true      # Whether to use per-patch pixel normalization
```

These parameters must match those used during training.
