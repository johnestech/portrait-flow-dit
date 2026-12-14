---
title: PortraitFlow-DiT
emoji: 🎞️
colorFrom: blue
colorTo: slate
sdk: gradio
sdk_version: 5.20.0
python_version: 3.11
app_file: app.py
suggested_hardware: zero-a10g
pinned: false
license: mit
short_description: From-scratch 162M Rectified Flow + REPA portrait DiT (zero OpenAI)
---

# PortraitFlow-DiT Studio

Interactive demo for **PortraitFlow-DiT**, a 162M-parameter Diffusion Transformer (`DiT-B/2`) trained from scratch on 110k hybrid human portraits (68k Real FFHQ + 42k curated FLUX.1 SFHQ-T2I) using:

- **Rectified Flow** velocity prediction with SD3 logit-normal sampling and Stage 2 resolution shift ($s=2.0$)
- **REPA + HASTE** layer-4 alignment to `facebook/dinov2-base` (>1.67x convergence speedup in controlled ablation)
- **Progressive `256px -> 512px`** training via scaled 2D axial RoPE over 16-channel `diffusers/FLUX.1-vae` latents
- **Zero OpenAI dependencies**: `google/flan-t5-large` (Cross-Attention) + `google/siglip2-base-patch16-256` (AdaLN-Zero)
- **Adaptive Projected Guidance (APG)** + 2nd-order **Heun ODE** solver + **SLERP** prompt morphing

### 4,000-Image Held-Out Benchmarks (512px, Heun 28 steps, APG w=5.0)

| Split | Samples | FID (Inception-v3) | FD-DINOv2 | SigLIP-2 Alignment |
| :--- | :---: | :---: | :---: | :---: |
| `val_ffhq` (Real) | 2,000 | **19.00** | **204.53** | **0.143** |
| `val_sfhq` (FLUX.1) | 2,000 | **19.43** | **142.88** | **0.152** |
