# HMAE-Infer Project Documentation

## Overview

HMAE-Infer is a standalone inference and deployment project for the HMAE (Hierarchical Masked Auto-Encoder) model. Core modules are extracted from the GDT training project, providing lightweight inference, reconstruction, and feature extraction capabilities.

---

## Directory Structure

```
hmae-infer/
├── configs/
│   └── infer_hmae_vit_b.yaml   # Inference config
├── docs/
│   └── architecture.md         # This document
├── engine/
│   ├── __init__.py             # Engine module exports
│   └── hmae.py                 # Quadtree decomposition engine
├── model/
│   ├── __init__.py             # Model factory
│   └── hvit.py                 # HMAE-ViT model definition
├── scripts/
│   └── run_infer.sh            # Inference launch script
├── infer.py                    # Main inference entry point
└── requirements.txt            # Dependency list
```

---

## File Details

### 1. `infer.py` — Main Inference Entry Point

The core script of the project, responsible for the complete inference pipeline.

#### Key Functions

| Function | Description |
|----------|-------------|
| `load_model(config, device)` | Loads the model and restores weights from a checkpoint. Automatically handles the `_orig_mod.` key prefix produced by `torch.compile`, compatible with weights saved during DDP training. |
| `preprocess_image(image_path, ...)` | Reads image → resize → Gaussian blur → Canny edge detection → quadtree decomposition, outputs the patches/coords/depths dict required by the model. |
| `infer_reconstruct(model, data, ...)` | **Full reconstruction mode**: feeds all patches into the encoder then decoder without masking, outputs the complete reconstruction. |
| `infer_mae(model, data, ...)` | **MAE mode**: randomly masks patches according to mask_ratio, encodes only visible patches, reconstructs masked patches. Returns reconstruction, mask, and loss. |
| `infer_features(model, data, ...)` | **Feature extraction mode**: runs only the encoder, returns CLS token and all patch token feature vectors for downstream classification/segmentation tasks. |
| `visualize_reconstruction(...)` | Reassembles patch-level predictions back onto a full canvas by coordinates, generating a side-by-side comparison of Original / Quadtree Grid / Reconstruction. Supports inverse denormalization for `norm_pix_loss`. |
| `run_inference(config, args)` | Top-level dispatch function. Parses input source (single image/directory), runs inference per image in the specified mode, and saves results. |
| `main()` | CLI entry point. Parses command-line arguments and merges with YAML config; CLI arguments take higher priority. |

#### Inference Pipeline

```
Input Image
  ↓
cv2 read → resize to img_size
  ↓
GaussianBlur → Canny edge detection
  ↓
HierarchicalMaskedAutoEncoder.process_single()
  → Adaptive quadtree decomposition
  → Output: patches [1, 1024, C, 32, 32] + coords [1, 1024, 4] + depths [1, 1024]
  ↓
┌─────────────────────────────────────────────────────────┐
│ reconstruct mode: model.reconstruct()                   │
│   → encoder(all patches) → decoder → full reconstruction│
│                                                         │
│ mae mode: model.forward()                               │
│   → random_masking → encoder(visible) → decoder         │
│   → returns loss + reconstruction + mask                │
│                                                         │
│ features mode: model.encode()                           │
│   → encoder(all patches) → CLS + patch features         │
└─────────────────────────────────────────────────────────┘
  ↓
visualize / save .pt feature file
```

---

### 2. `engine/hmae.py` — Quadtree Decomposition Engine

Extracted from `gdt/hmae.py` in the GDT project. Responsible for adaptively decomposing a single image into a variable-size patch sequence.

#### Class `Rect`

Represents a rectangular region (quadtree node) in the image.

| Method | Description |
|--------|-------------|
| `contains(edge_map)` | Counts edge pixels within this region, used as split priority |
| `get_size()` | Returns `(width, height)` |
| `get_coord()` | Returns `(x1, x2, y1, y2)` |

#### Class `HierarchicalMaskedAutoEncoder`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `fixed_length` | 1024 | Fixed output sequence length; padded with zeros if fewer leaves |
| `patch_size` | 32 | Each patch is uniformly resized to this size |

**`process_single(img_np, edge_np)` algorithm:**

1. Start from the root node (entire image), maintain a priority queue `active_nodes`
2. Pick the node with the most edge pixels; if region > 4px and has edges, split into 4 children
3. Nodes that cannot be split are moved to `final_leaves`
4. Loop until the total number of leaf nodes reaches `fixed_length`
5. Sort by spatial position `(y1, x1)` to maintain spatial consistency
6. Resize each leaf region's image patch to `patch_size × patch_size`
7. Pad with zero patches if fewer than `fixed_length` (zero coords are recognized as padding by the model)

**Output:**
- `patches`: `[fixed_length, C, patch_size, patch_size]` — normalized to [0, 1]
- `coords`: `[fixed_length, 4]` — each patch's position in the original image (x1, x2, y1, y2)
- `depths`: `[fixed_length]` — quadtree depth; deeper means more detail in that region

---

### 3. `engine/__init__.py` — Engine Module Exports

Exports the `HierarchicalMaskedAutoEncoder` class for convenient external imports via `from engine import HierarchicalMaskedAutoEncoder`.

---

### 4. `model/hvit.py` — HMAE-ViT Model Definition

Extracted from `model/hvit.py` in the GDT project. Contains the full HMAE encoder-decoder architecture. The inference version adds `encode()` and `reconstruct()` methods.

#### RoPE Components

| Component | Description |
|-----------|-------------|
| `rotate_half(x)` | Splits the last dimension in half and swaps with negation; the fundamental RoPE operation |
| `apply_rotary_pos_emb(q, k, cos, sin)` | Applies rotary position encoding to Query and Key tensors |
| `HMAERotaryEmbedding` | Generates rotary position encoding from 2D continuous coordinates (cx, cy). Uses patch center coordinates instead of discrete indices, adapting to the non-uniform patch layout produced by quadtree decomposition |

#### Transformer Modules

| Component | Description |
|-----------|-------------|
| `HMAEAttention` | Multi-head attention using PyTorch native `F.scaled_dot_product_attention` (auto-dispatches to FlashAttention), with integrated RoPE |
| `HMAEBlock` | Standard Transformer block: LayerNorm → Attention → Residual → LayerNorm → MLP → Residual |

#### Encoder `HMAEEncoder`

```
Input: x [B, N, patch_dim], coords [B, N, 4], depths [B, N], ids_keep [B, K]
  ↓
Linear patch_embed → [B, N, embed_dim]
  ↓
Structural embedding: (width, height, depth) → MLP → added to patch embedding
  ↓
RoPE: compute center coords from bbox → generate cos/sin
  ↓
Gather: select kept tokens by ids_keep (in full inference mode, ids_keep = all indices)
  ↓
Prepend CLS token
  ↓
N layers of HMAEBlock (with RoPE)
  ↓
LayerNorm → output [B, K+1, embed_dim]
```

#### Decoder `HMAEDecoder`

```
Input: encoder output [B, K+1, encoder_dim], coords, depths, ids_restore
  ↓
Linear projection to decoder_dim
  ↓
Remove CLS token, concatenate learnable MASK tokens
  ↓
Restore original spatial order via ids_restore → [B, N, decoder_dim]
  ↓
Structural embedding + RoPE (same as encoder)
  ↓
M layers of HMAEBlock
  ↓
LayerNorm → Linear head → output [B, N, patch_dim]
```

#### Wrapper Class `HMAEVIT`

| Method | Description |
|--------|-------------|
| `forward(patches, coords, depths)` | Training mode: random_masking → encoder → decoder → loss. Returns (loss, pred, mask) |
| `encode(patches, coords, depths)` | **Added for inference**: encodes all patches (no masking), returns encoder features [B, N+1, dim] including CLS token |
| `reconstruct(patches, coords, depths)` | **Added for inference**: full encode + decode, returns reconstruction [B, N, patch_dim] |
| `random_masking(B, N, device, coords)` | MAE random masking; padding tokens (coords width ≤ 0) are forced to be masked to avoid wasting compute |
| `forward_loss(targets, pred, mask, coords)` | Computes MSE loss with per-patch normalization (norm_pix_loss), automatically excludes padding tokens |

#### Model Variants

| Factory Function | Encoder | Decoder |
|------------------|---------|---------|
| `hvit_b()` | dim=768, depth=12, heads=12 | dim=512, depth=8, heads=16 |
| `hvit_l()` | dim=1024, depth=24, heads=16 | dim=512, depth=8, heads=16 |
| `hvit_xl()` | dim=1280, depth=32, heads=16 | dim=512, depth=8, heads=16 |

---

### 5. `model/__init__.py` — Model Factory

Provides the `create_model(model_type, **kwargs)` factory function. Dynamically instantiates the corresponding model variant based on the string `"hvit_b"` / `"hvit_l"` / `"hvit_xl"`.

---

### 6. `configs/infer_hmae_vit_b.yaml` — Inference Config File

Organized into four config blocks:

| Block | Key Fields | Description |
|-------|------------|-------------|
| `model` | `model_type`, `img_size`, `patch_size`, `in_channels`, `mask_ratio`, `fixed_length`, `norm_pix_loss` | Model architecture parameters; must match training config |
| `inference` | `checkpoint_path`, `device`, `use_bf16`, `batch_size` | Inference runtime parameters |
| `input` | `image_path`, `image_dir`, `img_extensions` | Input image source |
| `output` | `output_dir`, `save_reconstruction`, `save_features`, `save_quadtree_vis` | Output control |

CLI arguments `--checkpoint`, `--device`, `--output_dir` override the corresponding values in the config file.

---

### 7. `scripts/run_infer.sh` — Inference Launch Script

A shell convenience script that automatically detects whether the input is a single image or a directory, then invokes `infer.py`.

```bash
bash scripts/run_infer.sh <image_path_or_dir> [checkpoint_path] [mode]
```

- Argument 1 (required): image file path or directory path
- Argument 2 (optional): checkpoint path, defaults to `./checkpoints/latest_checkpoint.pth`
- Argument 3 (optional): inference mode, defaults to `reconstruct`, options: `mae` / `features`

---

### 8. `requirements.txt` — Dependency List

| Dependency | Purpose |
|------------|---------|
| `torch>=2.0.0` | Model inference, tensor operations, SDPA/FlashAttention |
| `numpy` | Numerical computation, image array operations |
| `opencv-python` | Image reading, resizing, Gaussian blur, Canny edge detection |
| `matplotlib` | Inference result visualization |
| `pyyaml` | YAML config file parsing |

Note: The `timm` library required by the GDT training project is no longer needed here, as `hvit.py` uses custom `HMAEBlock` instead of `timm`'s `Block`.
