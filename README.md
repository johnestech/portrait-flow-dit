# PortraitFlow-DiT

A PyTorch Diffusion Transformer (`DiT-B/2`, ~162M parameters) trained from scratch for 512x512 text-to-image portrait generation using Rectified Flow, REPA (DINOv2 representation alignment), and progressive `256px -> 512px` training over 16-channel `FLUX.1-vae` latents.

## Architecture

```text
Prompt ──┬─> Flan-T5-Large (128 tok, frozen) ──> CaptionProjector ──> Cross-Attention (12 blocks)
         └─> SigLIP-2 Base (pooled, frozen)  ──> PooledMLP ──┐
                                                             +──> AdaLN-Zero (12 blocks)
Timestep t (logit-normal, shifted) ──────────> TimeMLP ──────┘
                                                                      │
z_t = (1-t)z_0 + t*eps ──> 2x2 Patchify ──> 12x DiTBlock (2D RoPE, QK-Norm, SwiGLU) ──> Unpatchify ──> v_pred
                                                 │
                                    (Training only, block 4)
                                                 └──> REPA MLP ──> Cosine alignment to frozen DINOv2 patches
```

| Component | Choice | Details |
| :--- | :--- | :--- |
| **Backbone** | `PortraitDiT` (`src/dit.py`) | 12 blocks, `dim=768`, 12 heads, SwiGLU (`2048`), AdaLN-Zero, QK-RMSNorm, 2D axial RoPE |
| **Objective** | Rectified Flow (`src/flow.py`) | Velocity prediction $v = \epsilon - z_0$, logit-normal timestep sampling, Stage 2 shift $s = 2.0$ |
| **Alignment** | REPA + HASTE (`src/repa.py`) | Block-4 cosine alignment to `int8`-cached `facebook/dinov2-base` patches, annealed in final 15% of Stage 1 |
| **VAE** | `diffusers/FLUX.1-vae` | 16-channel `f8`, normalization `(z - 0.1159) * 0.3611` |
| **Text Encoders** | `google/flan-t5-large` + `google/siglip2-base-patch16-256` | Bidirectional 128-token Cross-Attention + pooled AdaLN conditioning |
| **Dataset** | FFHQ + SFHQ-T2I (110k train, 4k val) | 68k `Ryan-sjtu/ffhq512-caption` + 42k FLUX.1 SFHQ-T2I (`DALLE3` & `SDXL` excluded; 2k val each) |
| **Sampling** | Heun ODE + APG (`src/sampler.py`) | 2nd-order Heun solver with Adaptive Projected Guidance and SLERP prompt morphing |

## Structure

```text
portrait_flow_dit/
├── configs/
│   ├── dit_b2_stage1_256.yaml       # Stage 1 (256px) + REPA
│   ├── dit_b2_stage2_512.yaml       # Stage 2 (512px) progressive fine-tune
│   └── ablation_no_repa.yaml        # 15-epoch Flow-only baseline
├── src/
│   ├── config.py                    # YAML config loader
│   ├── rope.py                      # 2D axial RoPE with coordinate scaling
│   ├── dit.py                       # PortraitDiT model
│   ├── flow.py                      # Rectified Flow utilities
│   ├── repa.py                      # REPA projector, int8 DINOv2 quantization, annealing
│   ├── ema.py                       # Exponential Moving Average weights
│   ├── sampler.py                   # ODE solvers, CFG/APG guidance, SLERP
│   ├── vae.py                       # FLUX.1 16-channel VAE wrapper
│   ├── encoders.py                  # Flan-T5-Large + SigLIP-2 wrapper
│   ├── metrics.py                   # Fréchet distance
│   ├── cache.py                     # Dataset caching & val_stats builder
│   ├── dataset.py                   # Sharded PyTorch dataset
│   ├── train.py                     # Training loop with resume & inline eval
│   └── eval.py                      # FID, FD-DINOv2, and SigLIP-2 evaluation
├── notebooks/
│   ├── 01_prepare_cache.ipynb       # Build latent + DINOv2 shard cache
│   ├── 02_train_and_ablate.ipynb    # Stage 1 -> Stage 2 training & ablation
│   └── 03_evaluate_and_demo.ipynb   # Evaluation, inline generation, Gradio launch
└── app.py                           # Gradio web interface (512px)
```

## Quickstart

```bash
pip install -e .

# 1. Cache latents & DINOv2 features (requires Kaggle credentials for SFHQ-T2I)
python -m src.cache --config configs/dit_b2_stage1_256.yaml --stages 1 2

# 2. Train Stage 1 (256px) and Stage 2 (512px)
# Default batch sizes target a 40GB GPU; lower batch_size & raise grad_accum_steps on 16-24GB GPUs
python -m src.train --config configs/dit_b2_stage1_256.yaml
python -m src.train --config configs/dit_b2_stage2_512.yaml

# 3. Run the Gradio app (uses best_ema.pt)
python app.py --ckpt ./work/checkpoints/dit_b2_stage2_512/best_ema.pt
```

## Benchmarks

Evaluated on 4,000 held-out portraits (2,000 `val_ffhq` + 2,000 `val_sfhq`) using 28-step Heun ODE and APG (`w=5.0`, `eta=0.0`). Raw numbers are in [assets/benchmark_results.json](assets/benchmark_results.json).

| Model | Resolution | Split | Samples | FID $\downarrow$ | FD-DINOv2 $\downarrow$ | SigLIP-2 $\uparrow$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Stage 1 EMA (70 ep) | 256px | `val_ffhq` | 2,000 | 27.56 | 253.48 | 0.146 |
| Stage 1 EMA (70 ep) | 256px | `val_sfhq` | 2,000 | 28.95 | 206.36 | 0.154 |
| **Stage 2 EMA (+18 ep)** | **512px** | **`val_ffhq`** | **2,000** | **19.00** | **204.53** | **0.143** |
| **Stage 2 EMA (+18 ep)** | **512px** | **`val_sfhq`** | **2,000** | **19.43** | **142.88** | **0.152** |

![Stage 1 to Stage 2 Benchmark](assets/stage1_to_stage2_progress.png)

### Flow vs. Flow + REPA Ablation (15 Epochs, 256px)

Both runs trained from scratch with identical seed (`42`), data order, and batch size (`128`), evaluated on 500 held-out portraits at epochs 3, 6, 9, 12, and 15:

| Run | Metric | Ep 3 | Ep 6 | Ep 9 | Ep 12 | Ep 15 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Flow only (`--no-repa`) | FD-DINOv2 $\downarrow$ | 2571.3 | 1549.2 | 1138.2 | 964.4 | 902.6 |
| **Flow + REPA (DINOv2 L4)** | **FD-DINOv2 $\downarrow$** | **1981.5** | **1189.3** | **900.6** | **789.8** | **726.2** |
| Flow only (`--no-repa`) | SigLIP-2 $\uparrow$ | 0.0793 | 0.1132 | 0.1272 | 0.1364 | 0.1405 |
| **Flow + REPA (DINOv2 L4)** | **SigLIP-2 $\uparrow$** | **0.1060** | **0.1286** | **0.1379** | **0.1444** | **0.1468** |

![REPA Ablation Curve](assets/repa_ablation_curve.png)

## License

Code is released under the MIT License. Pretrained weights (`diffusers/FLUX.1-vae`, `google/flan-t5-large`, `google/siglip2-base-patch16-256`, `facebook/dinov2-base`) and datasets (`Ryan-sjtu/ffhq512-caption`, `SFHQ-T2I`) remain under their respective licenses.
