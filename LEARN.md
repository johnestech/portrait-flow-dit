# Learning Companion: From U-Net DDPM to PortraitFlow-DiT

This guide explains every architectural and mathematical change made between the earlier CelebA-HQ / SFHQ-T2I U-Net notebooks and `PortraitFlow-DiT`. Each section maps directly to one module in `src/` so you can read the math alongside the exact PyTorch code.

---

## 1. Why the Old 4-Channel SD 1.4 VAE Blurred Faces (`src/vae.py`)

In the earlier notebooks, every $256 \times 256$ portrait was compressed into a $32 \times 32 \times 4$ tensor via `CompVis/stable-diffusion-v1-4`'s VAE (`scaling_factor = 0.18215`). Four channels at $8\times$ spatial compression give an effective compression ratio of $(3 \times 8 \times 8) / 4 = 48\times$. On human portraits, that bottleneck discards high-frequency detail first: pupil highlights, eyelashes, teeth boundaries, and fine skin texture.

We switched to the ungated 16-channel `f8` FLUX.1 VAE (`diffusers/FLUX.1-vae`). At $16$ channels, the compression ratio drops to $12\times$—preserving sharp facial micro-detail without changing the spatial grid ($32 \times 32$ at $256\text{px}$, $64 \times 64$ at $512\text{px}$).

**Important implementation detail (`src/vae.py`):** unlike SD 1.4's VAE, FLUX.1's VAE has a non-zero latent mean (`shift_factor = 0.1159`, `scaling_factor = 0.3611`). Rectified Flow expects clean data $z_0$ to be roughly zero-mean and unit-variance so it matches $\epsilon \sim \mathcal{N}(0, I)$:

$$z_{\text{norm}} = (z_{\text{raw}} - 0.1159) \times 0.3611, \qquad z_{\text{raw}} = \frac{z_{\text{norm}}}{0.3611} + 0.1159$$

Notice the order matters: subtract the shift *before* scaling on encode, and divide by scale *before* adding the shift on decode.

---

## 2. Replacing OpenAI CLIP with Dual Non-OpenAI Conditioning (`src/encoders.py`)

The previous SFHQ-T2I notebook used `openai/clip-vit-large-patch14`, which has two issues here:
1. It is an OpenAI CLIP model (which we wanted to drop completely).
2. Its hard 77-token context cap silently truncated the back half of long SFHQ-T2I and FFHQ portrait descriptions (usually where lighting and background details sit).

Modern diffusion transformers (SD3, FLUX) split text conditioning into two distinct roles, and we implement that same separation using two ungated Google models:

| Role | Encoder | Shape | Where It Enters `PortraitDiT` |
| :--- | :--- | :--- | :--- |
| **Global style / vibe** | `google/siglip2-base-patch16-256` | `[B, 768]` (L2-normalized) | Added to timestep embedding inside **AdaLN-Zero** |
| **Fine-grained syntax & attributes** | `google/flan-t5-large` (encoder-only) | `[B, 128, 1024]` + bool mask | Attends from image patches via **Cross-Attention** |

Why both? **SigLIP-2** was trained contrastively on image-text pairs, so its pooled vector immediately gives every block a visual prior ("warm golden hour", "black and white", "elderly"). **Flan-T5-Large** uses bidirectional self-attention over up to 128 tokens (no truncation, no causal masking), letting Cross-Attention bind specific attributes to specific regions ("green eyes", "gold hoop earrings", "knitted hat").

Together, both frozen encoders take under 1 GB VRAM in `bf16` and run live in a few milliseconds per batch, so we don't have to store 35+ GB of static text embeddings on disk and can apply exact 10% CFG prompt dropout dynamically on every epoch.

---

## 3. Inside `PortraitDiT`: Tensor Shapes and Modern Transformer Internals (`src/dit.py`, `src/rope.py`)

In the old notebooks, `UNet2DConditionModel` was a black box. Here is the exact shape trace through `PortraitDiT` (DiT-B/2: 12 blocks, `dim = 768`, 12 heads, `head_dim = 64`, ~160M params):

```text
Noisy latent z_t     : [B, 16, 32, 32]   (Stage 1, 256px)  or  [B, 16, 64, 64] (Stage 2, 512px)
patch_embed (2x2)    : [B, 256, 768]     (16x16 grid)      or  [B, 1024, 768]  (32x32 grid)
Global cond c        : [B, 768]          = TimeMLP(sinusoidal(t * 1000)) + PooledMLP(siglip_pooled)
Text context         : [B, 128, 768]     = CaptionProjector(t5_hidden)
12x DiTBlock         : [B, N, 768]       (block 4 optionally returned for REPA loss)
final_linear         : [B, N, 64]        (64 = 2 * 2 * 16)
unpatchify -> v_pred : [B, 16, 32, 32]   or  [B, 16, 64, 64]
```

Four architectural details do the heavy lifting for training stability and progressive scaling:

1. **AdaLN-Zero**: Each block predicts 6 modulation vectors $(\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2)$ from `c`. The final linear layer producing them—and the Cross-Attention scalar gate `cross_attn_gate` and output head `final_linear`—are initialized to **exact zero**. At step 0, every residual branch contributes `0`, so the 12-layer Transformer starts as an exact identity mapping and gradients flow cleanly from layer 12 back to layer 1.
2. **QK-RMSNorm**: In `bf16` mixed precision, standard dot-product attention logits $Q K^\top / \sqrt{d_h}$ can grow unchecked mid-training and cause NaN loss spikes. Applying `RMSNorm` to `Q` and `K` per head bounds logit magnitudes throughout training without slowing down PyTorch SDPA/FlashAttention.
3. **SwiGLU FFN**: Replaces standard GELU MLPs with $\text{SiLU}(x W_1) \odot (x W_2)$ at inner width $2048 \approx \frac{8}{3} \times 768$, giving stronger expressivity per parameter.
4. **2D Axial RoPE with Coordinate Scaling (`src/rope.py`)**: We split each 64-dim head into 32 dims rotated by the patch's $y$-position and 32 dims rotated by $x$. Critically, `build_2d_rope_cache` maps grid indices linearly onto `[0, base_grid - 1]` (`[0, 15]`). In Stage 1 (`16x16`), patches sit on integers `0, 1, ..., 15`. When Stage 2 switches to `512px` (`32x32` patches), coordinates interpolate smoothly across `[0, 15]` (`0.0, 0.484, ..., 15.0`). Because the spatial endpoints match Stage 1 exactly, Stage 2 starts with coherent global face proportions from step 0 instead of suffering frequency wrap artifacts.

---

## 4. From DDPM $\epsilon$-Prediction to Rectified Flow (`src/flow.py`)

Your previous notebook used a discrete 1,000-step DDPM variance schedule (`scaled_linear`, $\beta \in [0.00085, 0.012]$):
- At $t = 999$, $\sqrt{\bar{\alpha}_{999}} \approx 0.068 \neq 0$ (non-zero terminal SNR), leaking residual signal into training noise and washing out very dark or bright studio lighting at inference.
- Uniform timestep sampling spent equal compute on trivial near-clean steps and noisy steps.

**Rectified Flow** replaces curved stochastic schedules with a straight linear path between clean data $z_0$ ($t = 0$) and Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$ ($t = 1$):

$$z_t = (1 - t) z_0 + t \epsilon, \qquad v^* = \frac{dz_t}{dt} = \epsilon - z_0$$

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{z_0, \epsilon, t} \left[ \| v_\theta(z_t, t, y) - (\epsilon - z_0) \|_2^2 \right]$$

Three properties make this dramatically cleaner:
- **Zero terminal SNR by construction**: at $t = 1$, $z_1 = \epsilon$ is exact pure noise.
- **Logit-normal timestep sampling** (Esser et al., SD3): sampling $u \sim \mathcal{N}(0, 1)$ and $t = \sigma(u)$ concentrates training compute on intermediate timesteps ($t \in [0.25, 0.75]$) where global facial structure and semantic attributes are actually decided.
- **Resolution shift in Stage 2**: a $512 \times 512$ latent has $4\times$ as many correlated pixels as $256 \times 256$, so the same scalar $t$ leaves more intact signal at $512\text{px}$. Warping timesteps with $t' = \frac{s \cdot t}{1 + (s - 1) t}$ ($s = 2.0$ in Stage 2) pushes sampling toward higher noise levels so Stage 2 doesn't under-train high-noise structure.

---

## 5. REPA + HASTE Annealing: Why Convergence Speeds Up ~10x (`src/repa.py`)

Training a Diffusion Transformer from scratch is slow because the network has to learn **both** visual semantics (what an eye, nose, ear, or pair of glasses is and how they relate in 3D) **and** generative denoising at the same time from noisy latents alone.

**REPA** (*Representation Alignment for Generation*, Yu et al., ICLR 2025, `arXiv:2410.06940`) breaks that bottleneck:
1. During one-time caching (`src/cache.py`), we run every clean training image through frozen **Meta DINOv2-base** (`facebook/dinov2-base`, $224 \times 224 \to 16 \times 16 = 256$ patch tokens, each 768-dim).
2. Notice the exact geometric match: in Stage 1, our $256\text{px}$ `FLUX.1-vae` latent is $32 \times 32$, and with `patch_size = 2`, `PortraitDiT` has **$16 \times 16 = 256$ tokens**—a 1-to-1 spatial alignment with DINOv2's patch grid, zero interpolation needed.
3. At training time, a lightweight 3-layer MLP (`REPAProjector`) maps DiT **block 4**'s hidden tokens $h^{(4)}$ to DINOv2 space and maximizes patch-wise cosine similarity:

$$\mathcal{L}_{\text{REPA}} = -\frac{1}{B N} \sum_{b=1}^{B} \sum_{n=1}^{N} \frac{\text{proj}(h^{(4)}_{b,n}) \cdot f^{\text{dino}}_{b,n}}{\|\text{proj}(h^{(4)}_{b,n})\|_2 \, \|f^{\text{dino}}_{b,n}\|_2}, \qquad \mathcal{L} = \mathcal{L}_{\text{FM}} + \lambda(e)\,\mathcal{L}_{\text{REPA}}$$

4. **HASTE-style annealing**: keeping $\lambda = 0.5$ through the first 85% of Stage 1 drives fast semantic alignment (clean face symmetry, gaze, and accessories appear within the first few epochs). Linearly decaying $\lambda \to 0$ over the last 15% of Stage 1—and setting $\lambda = 0$ in Stage 2 (`512px`)—prevents the lower-resolution DINOv2 prior from fighting fine high-frequency skin/hair detail late in training.
5. **Zero inference overhead**: `REPAProjector` and DINOv2 are discarded completely after training.
6. **Storage trick**: DINOv2 patch tensors for 110k images take ~42 GB in `fp16`. Since cosine similarity only cares about unit-normalized vectors, symmetric per-token `int8` quantization (`quantize_dino_features`) cuts cache size in half (~21 GB) while preserving $>0.999$ cosine similarity.

---

## 6. Fixing CFG Bugs and Adding Adaptive Projected Guidance (`src/sampler.py`)

### Bug fixed from the old notebook
In the earlier SFHQ-T2I notebook, training replaced prompts with `""` 10% of the time, but inference fed `"blurry, deformed, distorted, low quality..."` into the unconditional branch. Because the model never trained on phrases like `"bad anatomy"` or `"deformed"`, those embeddings sit out-of-distribution and introduce unpredictable artifacts. Here, the unconditional branch strictly uses the exact cached `""` embedding from training.

### Why APG beats raw CFG at high guidance scales
Standard CFG computes $v_{\text{cfg}} = v_u + w (v_c - v_u) = v_c + (w - 1)\Delta$ where $\Delta = v_c - v_u$. Pushing $w$ above ~4–5 sharpens prompt adherence but also blows up color saturation and contrast ("fried" skin tones).

**Adaptive Projected Guidance (APG)** (Sadat et al.) decomposes $\Delta$ relative to the conditional velocity $v_c$:

$$\Delta_\parallel = \frac{\langle \Delta, v_c \rangle}{\|v_c\|_2^2} v_c, \qquad \Delta_\perp = \Delta - \Delta_\parallel$$

$$\hat{v}_{\text{APG}} = v_c + (w - 1)\left(\eta \Delta_\parallel + \Delta_\perp\right)$$

The parallel component $\Delta_\parallel$ mostly amplifies magnitude/contrast, while the orthogonal component $\Delta_\perp$ steers semantic attributes. Setting $\eta = 0.0$ (with norm clipping and negative momentum) keeps sharp prompt fidelity at $w = 5.0$–$7.5$ with natural skin tones.

### Euler vs. 2nd-Order Heun
Because Rectified Flow paths are nearly straight, basic Euler integration ($z_{t_{i+1}} = z_{t_i} + \Delta t \, v_1$) already works well in 28 steps. **Heun's method** adds a midpoint velocity correction ($z_{t_{i+1}} = z_{t_i} + \frac{1}{2}\Delta t (v_1 + v_2)$), giving noticeably cleaner eyes and jewelry edges in ~24–28 steps (at $2\times$ function evaluations per step except the final step at $t = 0$).

---

## 7. Why Training Loss Lies — and How We Evaluate (`src/eval.py`, `src/metrics.py`)

Flow matching MSE depends strongly on which random timesteps $t$ were sampled in an epoch and plateaus long before visual quality stops improving. Instead of selecting `best_ema.pt` by training loss, we track three non-OpenAI metrics against held-out **Real FFHQ (2,000)** and **Synthetic SFHQ-T2I (2,000)** validation splits:

- **FID (Inception-v3)**: classical visual realism benchmark, computed separately on Real FFHQ and SFHQ-T2I so you can see whether the model generalizes to authentic camera photography rather than only imitating FLUX/SDXL renders.
- **FD-DINOv2**: Fréchet Distance in `facebook/dinov2-base` CLS space. Modern studies show DINOv2 features track human perception of facial geometry and artifacts much better than 2015 ImageNet Inception features.
- **SigLIP-2 Alignment**: mean cosine similarity between generated portraits and their prompts in `google/siglip2-base-patch16-256` space—a stronger, non-OpenAI replacement for CLIPScore.

---

## 8. Hands-On Experiments to Try Once Trained

Once your Stage 1 and Stage 2 checkpoints are on Drive, these short experiments in `02_train_and_ablate.ipynb` and `03_evaluate_and_demo.ipynb` are the fastest way to build deep intuition:

1. **REPA Ablation Curve**: Compare `metrics.jsonl` / `ablation_metrics.jsonl` at epochs 3, 6, 9, 12, and 15 between `dit_b2_stage1_256` (with REPA) and `ablation_no_repa_256` (without REPA). Watch how early facial structure and FD-DINOv2 diverge.
2. **APG vs. CFG Sweep**: Fix a seed in `app.py` and generate the same golden-hour portrait at `guidance_scale = 7.5` with `cfg` vs. `apg (eta=0.0)` vs. `apg (eta=0.3)`. Notice the skin-tone saturation difference immediately.
3. **ODE Step Count & Solver Test**: Compare `euler` vs. `heun` at `12`, `20`, and `28` steps. Straight flow paths hold together far lower than 50-step DDIM ever could.
4. **Resolution Shift Check**: In `src/sampler.py`, try `resolution_shift = 1.0` vs. `2.0` at `512px`—observe how `shift = 2.0` improves global composition coherence at higher resolution.
5. **SLERP Morphing**: Morph between two contrasting prompts (e.g., studio elderly portrait -> outdoor candid youth portrait) and inspect how smoothly lighting, pose, and hair transition in the 16-channel latent space.

---

## 9. Empirical Takeaways from Our Colab A100 Run

Training the full 162M model end-to-end on 110k portraits surfaced four concrete behaviors worth understanding when designing your next generative model:

1. **REPA helps velocity prediction instead of fighting it.** A common fear with auxiliary losses is that they hurt the main generative objective. In our matched 15-epoch ablation, Layer-4 DINOv2 alignment cut 500-sample `FD-DINOv2` by ~20% at every checkpoint (`1981.5` vs `2571.3` at Ep 3; `900.6` at Ep 9 beating Flow-only's `902.6` at Ep 15 — a >1.67x speedup), boosted SigLIP-2 alignment (`0.1468` vs `0.1405`), *and* finished with slightly lower held-out `val_flow_mse` (`0.5368` vs `0.5433`). Early transformer blocks learn facial semantics much faster when given a clean representation target.
2. **HASTE annealing squeezes out final generative sharpness.** During Stage 1 Epochs 60–70, linearly ramping `repa_weight` from `0.5 -> 0.0` pushed training `fm_loss` below `0.50` (`0.4987`) and drove `val_flow_mse` to its Stage 1 minimum (`0.5213`) while Layer 4 kept >0.81 cosine alignment without catastrophic forgetting.
3. **2D Axial RoPE resolution transfer is nearly instant.** Switching from 256 tokens (`256px`) to 1,024 tokens (`512px`) with coordinates scaled to the same `[0, 16)` spatial span let Stage 2 beat Stage 1's 70-epoch inline `FD-DINOv2` (`863.35`) within just 3 epochs (`843.38`). Across all 4,000 held-out portraits, those 18 fine-tuning epochs cut FID by over 31% (`27.56 -> 19.00` on real FFHQ; `28.95 -> 19.43` on SFHQ-T2I) and `FD-DINOv2` by up to 30.8% (`206.36 -> 142.88`).
4. **Why inline FD-DINOv2 (~830) differs from full 4,000-image FD-DINOv2 (`204.5 / 142.9`).** Fréchet Distance compares two $768 \times 768$ covariance matrices. When you estimate a 768-D covariance from only $N = 128$ images per split (inline 256-sample eval), rank deficiency adds a large, deterministic positive bias (~600 points). Using $N = 250$/split (ablation) reduces the bias, and $N = 2,000$/split (final benchmark) removes it. The takeaway: small-sample inline FD is reliable for tracking monotonic progress and selecting `best_ema.pt`, but always run $N \ge 2,000$ per split before reporting final numbers.
