# PortraitFlow-DiT

A from-scratch PyTorch Diffusion Transformer (`DiT-B/2`, ~160M parameters) for photorealistic text-to-image portrait synthesis, trained on a single Google Colab Pro A100 using **Rectified Flow**, **REPA (DINOv2 representation alignment)**, **progressive `256px -> 512px` 16-channel `FLUX.1-vae` latents**, and **zero OpenAI dependencies**.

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
| **Training Corpus** | Hybrid Real + Synthetic (~110k train, 4k val) | 68k real `Ryan-sjtu/ffhq512-caption` + 42k curated `FLUX1_pro` SFHQ-T2I (2k held-out val each) |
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

1. Open [notebooks/01_prepare_cache.ipynb](notebooks/01_prepare_cache.ipynb) on a Colab **A100 GPU** runtime to mount Google Drive (`/content/drive/MyDrive/portrait_flow_dit`), run the GPU test suite, and build the permanent sharded 256px/512px latent + `int8` DINOv2 cache once (~15–20 min).
2. Run [notebooks/02_train_and_ablate.ipynb](notebooks/02_train_and_ablate.ipynb) for Stage 1 (`256px`, 70 epochs) $\to$ Stage 2 (`512px`, 18 epochs). Checkpoints auto-save to Drive every 5 epochs and resume seamlessly after any disconnect. Optionally run the matched 15-epoch `--no-repa` ablation cell.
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

*Measured on held-out Real FFHQ (2,000) and SFHQ-T2I (2,000) prompts using `heun`, 28 steps, `apg` (`w=5.0`, `eta=0.0`). Populated after the Colab A100 run.*

| Model | Resolution | Split | FID (Inception-v3) | FD-DINOv2 | SigLIP-2 Alignment |
| :--- | :---: | :--- | :---: | :---: | :---: |
| PortraitFlow-DiT (Stage 1 EMA) | 256px | `val_ffhq` | *pending A100 run* | *pending* | *pending* |
| PortraitFlow-DiT (Stage 1 EMA) | 256px | `val_sfhq` | *pending A100 run* | *pending* | *pending* |
| PortraitFlow-DiT (Stage 2 EMA) | 512px | `val_ffhq` | *pending A100 run* | *pending* | *pending* |
| PortraitFlow-DiT (Stage 2 EMA) | 512px | `val_sfhq` | *pending A100 run* | *pending* | *pending* |

### Controlled Flow vs. Flow + REPA Ablation (15 Epochs, 256px)

*Tracked inline on identical seeds at epochs 3, 6, 9, 12, and 15 (`ablation_metrics.jsonl`).*

| Run | Ep 3 FD-DINOv2 | Ep 6 FD-DINOv2 | Ep 9 FD-DINOv2 | Ep 12 FD-DINOv2 | Ep 15 FD-DINOv2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Rectified Flow only (`--no-repa`) | *pending* | *pending* | *pending* | *pending* | *pending* |
| Rectified Flow + REPA (DINOv2) | *pending* | *pending* | *pending* | *pending* | *pending* |

## License

Code is released under the MIT License. Pretrained components (`diffusers/FLUX.1-vae`, `google/flan-t5-large`, `google/siglip2-base-patch16-256`, `facebook/dinov2-base`) and datasets (`Ryan-sjtu/ffhq512-caption`, `SFHQ-T2I`) remain under their respective licenses.
