---
license: mit
pipeline_tag: text-to-image
library_name: pytorch
tags:
  - diffusion-transformer
  - dit
  - rectified-flow
  - repa
  - portraits
  - text-to-image
  - non-openai
datasets:
  - Ryan-sjtu/ffhq512-caption
---

# PortraitFlow-DiT (162M)

A custom from-scratch PyTorch Diffusion Transformer (`DiT-B/2`, ~162M parameters) trained for photorealistic 512x512 human portrait generation on a single Google Colab Pro A100-40GB with **zero OpenAI dependencies**.

## Architecture & Pretrained Stack

- **Backbone**: Custom `PortraitDiT` (12 blocks, `dim=768`, 12 heads, SwiGLU `2048`, AdaLN-Zero, QK-RMSNorm, 2D axial RoPE with progressive coordinate scaling, Cross-Attention)
- **Objective**: Rectified Flow velocity prediction ($v = \epsilon - z_0$) with logit-normal timestep sampling + Stage 1 Layer-4 DINOv2 REPA (HASTE-annealed in final 15%)
- **VAE**: `diffusers/FLUX.1-vae` (16-channel `f8`, `shift=0.1159`, `scale=0.3611`)
- **Text Conditioning**: `google/flan-t5-large` (encoder-only, 128 tokens) + `google/siglip2-base-patch16-256` (pooled L2-normalized)
- **Training Data**: 110,000 hybrid portraits — 68,000 real `Ryan-sjtu/ffhq512-caption` + 42,000 pure FLUX.1 curated SFHQ-T2I (`DALLE3` and `SDXL` excluded)

## Benchmarks (4,000 Held-Out Portraits, 28-Step Heun ODE, APG w=5.0)

| Checkpoint | Resolution | Split | Samples | FID (Inception-v3) | FD-DINOv2 | SigLIP-2 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `stage1_best_ema.pt` | 256px | `val_ffhq` | 2,000 | 27.56 | 253.48 | 0.146 |
| `stage1_best_ema.pt` | 256px | `val_sfhq` | 2,000 | 28.95 | 206.36 | 0.154 |
| **`best_ema.pt` (Stage 2)** | **512px** | **`val_ffhq`** | **2,000** | **19.00** | **204.53** | **0.143** |
| **`best_ema.pt` (Stage 2)** | **512px** | **`val_sfhq`** | **2,000** | **19.43** | **142.88** | **0.152** |

## Controlled 15-Epoch REPA Ablation (256px, 500 Held-Out Portraits)

| Run | Ep 3 FD-DINOv2 | Ep 6 | Ep 9 | Ep 12 | Ep 15 | Ep 15 SigLIP-2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rectified Flow only (`--no-repa`) | 2571.3 | 1549.2 | 1138.2 | 964.4 | 902.6 | 0.1405 |
| **Rectified Flow + REPA (DINOv2 L4)** | **1981.5** | **1189.3** | **900.6** | **789.8** | **726.2** | **0.1468** |

REPA reaches `FD-DINOv2 = 900.6` by Epoch 9, beating pure Rectified Flow at Epoch 15 (`902.6`) for a **>1.67x** convergence speedup.

## Files Included

- `best_ema.pt`: Stage 2 512px EMA weights (`bfloat16`, ~325 MB)
- `stage1_best_ema.pt`: Stage 1 256px EMA weights (if uploaded)
- `benchmark_results.json`: Full structured benchmark & ablation logs
- `repa_ablation_curve.png` & `stage1_to_stage2_progress.png`: Evaluation charts
