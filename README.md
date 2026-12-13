# PortraitFlow-DiT

A from-scratch PyTorch Diffusion Transformer (`DiT-B/2`, ~162M parameters) for photorealistic text-to-image portrait synthesis, trained on a single Google Colab Pro A100-40GB using **Rectified Flow**, **REPA (DINOv2 representation alignment)**, **progressive `256px -> 512px` 16-channel `FLUX.1-vae` latents**, and **zero OpenAI dependencies**.

For a full technical walkthrough of the architecture, math, and differences from standard U-Net DDPM pipelines, see [LEARN.md](LEARN.md).

## Architecture Overview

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
| **Generative Backbone** | Custom `PortraitDiT` (`src/dit.py`) | 12 blocks, `dim=768`, 12 heads, SwiGLU (`2048`), AdaLN-Zero, QK-RMSNorm, 2D axial RoPE |
| **Training Objective** | Rectified Flow (`src/flow.py`) | Velocity prediction $v = \epsilon - z_0$, SD3 logit-normal sampling, Stage 2 shift $s = 2.0$ |
| **Alignment Acceleration** | REPA + HASTE (`src/repa.py`) | Block-4 cosine alignment to `int8`-cached `facebook/dinov2-base` patches, annealed in final 15% of Stage 1 |
| **Latent Autoencoder** | `diffusers/FLUX.1-vae` (ungated) | 16-channel `f8`, exact normalization `(z - 0.1159) * 0.3611` |
| **Text Conditioning** | `google/flan-t5-large` + `google/siglip2-base-patch16-256` | Ungated, non-OpenAI, bidirectional 128-token Cross-Attention + visually grounded pooled AdaLN |
| **Training Corpus** | Hybrid Real + Synthetic (110k train, 4k val) | 68k real `Ryan-sjtu/ffhq512-caption` + 42k pure FLUX.1 curated SFHQ-T2I (`DALLE3` & `SDXL` excluded; 2k held-out val each) |
| **Inference Guidance** | APG & CFG + Heun/Euler ODE (`src/sampler.py`) | Orthogonal gradient projection prevents high-scale oversaturation; supports SLERP prompt morphing |

## Repository Structure

```text
portrait_flow_dit/
├── configs/
│   ├── dit_b2_stage1_256.yaml       # Stage 1 (256px) + REPA config
│   ├── dit_b2_stage2_512.yaml       # Stage 2 (512px) 2D RoPE progressive fine-tune
│   └── ablation_no_repa.yaml        # Matched 15-epoch Flow-only baseline
├── src/
│   ├── config.py                    # Typed dataclass config loader + CLI overrides
│   ├── rope.py                      # 2D axial RoPE with progressive coordinate scaling
│   ├── dit.py                       # From-scratch PortraitDiT backbone
│   ├── flow.py                      # Rectified Flow interpolation & logit-normal sampling
│   ├── repa.py                      # REPA projector, int8 DINOv2 quantization, HASTE schedule
│   ├── ema.py                       # Float32 warmup EMA with safe eval swap
│   ├── sampler.py                   # Euler/Heun ODE solvers, CFG, APG, trajectory & SLERP
│   ├── vae.py                       # FLUX.1 16-channel VAE wrapper
│   ├── encoders.py                  # Dual Flan-T5-Large + SigLIP-2 text encoders
│   ├── metrics.py                   # Float64 Fréchet distance via symmetric eigendecomposition
│   ├── cache.py                     # Idempotent hybrid dataset caching & val_stats builder
│   ├── dataset.py                   # Shard-buffered PyTorch IterableDataset
│   ├── train.py                     # Atomic auto-resuming trainer + inline eval + grids
│   └── eval.py                      # FID, FD-DINOv2, SigLIP-2 & score-only legacy baseline eval
├── notebooks/
│   ├── 01_prepare_cache.ipynb       # Mount Drive, run GPU tests, cache latents + DINOv2 once
│   ├── 02_train_and_ablate.ipynb    # Auto-resuming Stage 1 -> Stage 2 + 15-epoch REPA ablation
│   └── 03_evaluate_and_demo.ipynb   # Full 4,000-image benchmark, evolution video, Gradio launch
├── tests/                           # Fast CPU unit tests + @pytest.mark.gpu integration tests
├── app.py                           # Gradio Studio (APG/CFG, Heun/Euler, trajectory, SLERP morphing)
└── LEARN.md                         # Deep-dive technical companion
```

## Quickstart on Google Colab Pro (A100)

1. Open [notebooks/01_prepare_cache.ipynb](notebooks/01_prepare_cache.ipynb) on a Colab **A100 GPU** runtime to mount Google Drive (`/content/drive/MyDrive/portrait_flow_dit`), run the GPU test suite, and build the permanent sharded 256px/512px latent + `int8` DINOv2 cache once (~1.1 hrs, 38.4 GB on Drive).
2. Run [notebooks/02_train_and_ablate.ipynb](notebooks/02_train_and_ablate.ipynb) for Stage 1 (`256px`, 70 epochs, ~6.3 hrs) $\to$ Stage 2 (`512px`, 18 epochs, ~4.7 hrs). Checkpoints auto-save to Drive every 5 epochs and resume seamlessly after any disconnect. Optionally run the matched 15-epoch `--no-repa` ablation cell (~1.3 hrs).
3. Run [notebooks/03_evaluate_and_demo.ipynb](notebooks/03_evaluate_and_demo.ipynb) to score the trained EMA checkpoints on all 4,000 held-out portraits (`val_ffhq` + `val_sfhq`), render the epoch-evolution video, and launch `app.py`.

## Running Tests Locally

```bash
pip install -e ".[dev]"
pytest tests/ -m "not gpu" -v
```

On a CUDA GPU (Colab A100), run the full suite including live FLUX.1-vae and dual encoder checks:

```bash
pytest tests/ -v
```

## Benchmarks

Measured on a single Colab Pro **NVIDIA A100-SXM4-40GB** across all 4,000 held-out portraits (2,000 real `val_ffhq` + 2,000 curated FLUX.1 `val_sfhq`) using the 2nd-order **Heun ODE solver** (28 steps) and **APG** (`w=5.0`, `eta=0.0`). Raw numbers are recorded in [assets/benchmark_results.json](assets/benchmark_results.json).

| Model | Resolution | Split | Samples | FID (Inception-v3) $\downarrow$ | FD-DINOv2 $\downarrow$ | SigLIP-2 Alignment $\uparrow$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| PortraitFlow-DiT (Stage 1 EMA, 70 ep) | 256px | `val_ffhq` | 2,000 | 27.56 | 253.48 | 0.146 |
| PortraitFlow-DiT (Stage 1 EMA, 70 ep) | 256px | `val_sfhq` | 2,000 | 28.95 | 206.36 | 0.154 |
| **PortraitFlow-DiT (Stage 2 EMA, +18 ep)** | **512px** | **`val_ffhq`** | **2,000** | **19.00** | **204.53** | **0.143** |
| **PortraitFlow-DiT (Stage 2 EMA, +18 ep)** | **512px** | **`val_sfhq`** | **2,000** | **19.43** | **142.88** | **0.152** |

![Stage 1 to Stage 2 4,000-Image Benchmark Gain](assets/stage1_to_stage2_progress.png)

Progressive `256px -> 512px` fine-tuning with scaled 2D axial RoPE coordinates and SD3 resolution shift ($s=2.0$) cut FID by **31.1%** on real FFHQ (`27.56 -> 19.00`) and **32.9%** on SFHQ-T2I (`28.95 -> 19.43`), while dropping FD-DINOv2 by **19.3%** (FFHQ) and **30.8%** (SFHQ).

### Controlled Flow vs. Flow + REPA Ablation (15 Epochs, 256px)

Both runs trained from scratch with identical seed (`42`), data order, DiT-B/2 weights, and batch size (`128`), evaluated inline on 500 held-out portraits (`250 val_ffhq` + `250 val_sfhq`) at epochs 3, 6, 9, 12, and 15:

| Run | Metric | Ep 3 (2.6k) | Ep 6 (5.2k) | Ep 9 (7.7k) | Ep 12 (10.3k) | Ep 15 (12.9k) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Rectified Flow only (`--no-repa`) | FD-DINOv2 $\downarrow$ | 2571.3 | 1549.2 | 1138.2 | 964.4 | 902.6 |
| **Rectified Flow + REPA (DINOv2 L4)** | **FD-DINOv2 $\downarrow$** | **1981.5** | **1189.3** | **900.6** | **789.8** | **726.2** |
| Rectified Flow only (`--no-repa`) | SigLIP-2 $\uparrow$ | 0.0793 | 0.1132 | 0.1272 | 0.1364 | 0.1405 |
| **Rectified Flow + REPA (DINOv2 L4)** | **SigLIP-2 $\uparrow$** | **0.1060** | **0.1286** | **0.1379** | **0.1444** | **0.1468** |

![Controlled REPA Ablation Convergence Curve](assets/repa_ablation_curve.png)

REPA reached `FD-DINOv2 = 900.6` by Epoch 9, beating pure Rectified Flow at Epoch 15 (`902.6`, a **>1.67x** convergence speedup) and maintaining a **18–23%** perceptual quality advantage plus stronger prompt adherence at every checkpoint—even while lowering `val_flow_mse` (`0.5368` vs `0.5433` at Ep 15).

### Generated Visual Artifacts on Google Drive

Full-resolution visual outputs and H.264 videos from the A100 run are persisted under `/content/drive/MyDrive/portrait_flow_dit/eval_outputs/`:
- `showcase_hero_512px.png` — 2x4 fixed-seed 512px showcase portraits (`APG w=5.0`, 28-step Heun)
- `apg_vs_cfg_512px.png` — side-by-side standard CFG vs APG (`w=7.5`) saturation comparison
- `stage2_512/samples_val_ffhq_512px.png` & `samples_val_sfhq_512px.png` — 4x4 held-out validation montages
- `training_evolution.mp4` — H.264 time-lapse across Stage 1 (Ep 5–70) and Stage 2 (Ep 3–18)
- `studio_trajectory_512px.mp4` & `studio_morph_512px.mp4` — verified `app.py` Gradio Studio trajectory and SLERP morph renders

## License

Code is released under the MIT License. Pretrained components (`diffusers/FLUX.1-vae`, `google/flan-t5-large`, `google/siglip2-base-patch16-256`, `facebook/dinov2-base`) and datasets (`Ryan-sjtu/ffhq512-caption`, `SFHQ-T2I`) remain under their respective licenses.
