from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import gradio as gr
import numpy as np
from PIL import Image
import torch

from src.dit import PortraitDiT
from src.encoders import DualTextEncoder
from src.eval import load_ema_model
from src.sampler import sample_flow_ode, slerp
from src.vae import FluxVAEWrapper

try:
    import spaces
except ImportError:
    spaces = None


RESOLUTION = 512
DEFAULT_SOLVER = "heun"
DEFAULT_GUIDANCE_MODE = "apg"
DEFAULT_APG_ETA = 0.0
DEFAULT_STEPS = 28
DEFAULT_GUIDANCE_SCALE = 5.0
DEFAULT_NUM_IMAGES = 4

DEFAULT_HF_REPO = "johnestech/portrait-flow-dit"
DEFAULT_HF_FILENAME = "best_ema.pt"

DEFAULT_CKPT_CANDIDATES = (
    "./work/checkpoints/dit_b2_stage2_512/best_ema.pt",
    "./checkpoints/best_ema.pt",
    "./best_ema.pt",
)


def _gpu_task(duration: int):
    if spaces is not None:
        return spaces.GPU(duration=duration)

    def _decorator(fn):
        return fn

    return _decorator


def resolve_checkpoint_path(
    explicit_path: str | None = None,
    hf_repo_id: str | None = None,
    hf_filename: str = "best_ema.pt",
) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    env_path = os.environ.get("PORTRAIT_FLOW_CKPT")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    for candidate in DEFAULT_CKPT_CANDIDATES:
        if Path(candidate).exists():
            return Path(candidate)

    repo_id = hf_repo_id or os.environ.get("HF_MODEL_REPO") or DEFAULT_HF_REPO
    filename = os.environ.get("HF_MODEL_FILENAME", hf_filename)
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


def _tensor_to_uint8_rgb(tensor: torch.Tensor) -> np.ndarray:
    arr = ((tensor.float().clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
    return arr.permute(0, 2, 3, 1).cpu().numpy()


def _write_mp4(frames: list[np.ndarray], fps: int = 8) -> str:
    raw = tempfile.NamedTemporaryFile(suffix="_raw.mp4", delete=False)
    raw.close()
    h, w, _ = frames[0].shape
    writer = cv2.VideoWriter(raw.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    if shutil.which("ffmpeg"):
        h264 = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        h264.close()
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", raw.name,
                "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                h264.name,
            ],
            check=False,
        )
        if res.returncode == 0:
            Path(raw.name).unlink(missing_ok=True)
            return h264.name
        Path(h264.name).unlink(missing_ok=True)
    return raw.name


def _is_zerogpu_env() -> bool:
    return bool(spaces is not None or os.environ.get("SPACES_ZERO_GPU") == "1")


class PortraitEngine:
    def __init__(self, ckpt_path: str | Path, lazy_cuda: bool | None = None) -> None:
        self.lazy_cuda = _is_zerogpu_env() if lazy_cuda is None else bool(lazy_cuda)
        if self.lazy_cuda:
            self.device = torch.device("cpu")
            self.dtype = torch.bfloat16
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = (
                torch.bfloat16
                if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
                else torch.float32
            )

        self.model: PortraitDiT
        self.model, self.meta = load_ema_model(ckpt_path, device=self.device, dtype=self.dtype)
        self.vae = FluxVAEWrapper(device=self.device, dtype=self.dtype)
        self.text_encoder = DualTextEncoder(device=self.device, dtype=self.dtype)

    def _ensure_device(self) -> None:
        if not torch.cuda.is_available():
            return
        target_dev = torch.device("cuda")
        target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        if self.device == target_dev and self.dtype == target_dtype:
            return

        self.device = target_dev
        self.dtype = target_dtype

        self.model.to(device=target_dev, dtype=target_dtype)
        self.vae.vae.to(device=target_dev, dtype=target_dtype)
        self.vae.device = target_dev
        self.vae.dtype = target_dtype

        self.text_encoder.t5_encoder.to(device=target_dev, dtype=target_dtype)
        self.text_encoder.siglip_model.to(device=target_dev, dtype=target_dtype)
        self.text_encoder.device = target_dev
        self.text_encoder.dtype = target_dtype
        self.text_encoder._uncond_t5 = self.text_encoder._uncond_t5.to(device=target_dev, dtype=target_dtype)
        self.text_encoder._uncond_mask = self.text_encoder._uncond_mask.to(device=target_dev)
        self.text_encoder._uncond_siglip = self.text_encoder._uncond_siglip.to(device=target_dev, dtype=target_dtype)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        num_images: int = DEFAULT_NUM_IMAGES,
        steps: int = DEFAULT_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        seed: int = 42,
    ) -> list[Image.Image]:
        self._ensure_device()
        bsz = int(num_images)
        latent_hw = RESOLUTION // 8

        t5_c, mask_c, sig_c = self.text_encoder.encode([prompt] * bsz, cfg_drop_prob=0.0)
        t5_u, mask_u, sig_u = self.text_encoder.get_uncond_embeddings(bsz)

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        noise = torch.randn(
            (bsz, self.model.in_channels, latent_hw, latent_hw),
            generator=gen,
            device=self.device,
            dtype=self.dtype,
        )

        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")
        ):
            z0 = sample_flow_ode(
                self.model,
                noise,
                t5_c,
                mask_c,
                sig_c,
                t5_u,
                mask_u,
                sig_u,
                steps=int(steps),
                solver=DEFAULT_SOLVER,
                guidance_mode=DEFAULT_GUIDANCE_MODE,
                guidance_scale=float(guidance_scale),
                apg_eta=DEFAULT_APG_ETA,
                resolution_shift=2.0,
            )

        decoded = self.vae.decode(z0)
        return [Image.fromarray(arr) for arr in _tensor_to_uint8_rgb(decoded)]

    @torch.no_grad()
    def morph(
        self,
        prompt_a: str,
        prompt_b: str,
        num_frames: int = 9,
        steps: int = 24,
        seed_a: int = 101,
        seed_b: int = 202,
    ) -> tuple[list[Image.Image], str]:
        self._ensure_device()
        n = int(num_frames)
        latent_hw = RESOLUTION // 8

        t5_a, mask_a, sig_a = self.text_encoder.encode([prompt_a], cfg_drop_prob=0.0)
        t5_b, mask_b, sig_b = self.text_encoder.encode([prompt_b], cfg_drop_prob=0.0)
        t5_u, mask_u, sig_u = self.text_encoder.get_uncond_embeddings(n)

        gen_a = torch.Generator(device=self.device).manual_seed(int(seed_a))
        gen_b = torch.Generator(device=self.device).manual_seed(int(seed_b))
        z_a = torch.randn((1, self.model.in_channels, latent_hw, latent_hw), generator=gen_a, device=self.device, dtype=self.dtype)
        z_b = torch.randn((1, self.model.in_channels, latent_hw, latent_hw), generator=gen_b, device=self.device, dtype=self.dtype)

        alphas = np.linspace(0.0, 1.0, n)
        noises = torch.cat([slerp(z_a, z_b, float(a)) for a in alphas], dim=0)
        t5_seq = torch.cat([(1.0 - a) * t5_a + a * t5_b for a in alphas], dim=0).to(dtype=self.dtype)
        mask_union = (mask_a | mask_b).expand(n, -1)
        sig_seq = torch.cat([(1.0 - a) * sig_a + a * sig_b for a in alphas], dim=0).to(dtype=self.dtype)
        sig_seq = torch.nn.functional.normalize(sig_seq.float(), dim=-1).to(dtype=self.dtype)

        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")
        ):
            z0 = sample_flow_ode(
                self.model,
                noises,
                t5_seq,
                mask_union,
                sig_seq,
                t5_u,
                mask_u,
                sig_u,
                steps=int(steps),
                solver=DEFAULT_SOLVER,
                guidance_mode=DEFAULT_GUIDANCE_MODE,
                guidance_scale=DEFAULT_GUIDANCE_SCALE,
                apg_eta=DEFAULT_APG_ETA,
                resolution_shift=2.0,
            )

        decoded = self.vae.decode(z0)
        rgb_frames = list(_tensor_to_uint8_rgb(decoded))
        loop_frames = rgb_frames + rgb_frames[-2:0:-1]
        video_path = _write_mp4(loop_frames, fps=8)
        return [Image.fromarray(f) for f in rgb_frames], video_path


GENERATE_EXAMPLES = [
    ["a man with glasses and a beard"],
    ["a smiling woman with curly hair"],
    ["an old man wearing a hat"],
    ["a young woman with freckles"],
    ["a man wearing a suit and tie"],
    ["a woman with braids smiling"],
    ["a man smiling outdoors"],
    ["a young man with short dark hair"],
    ["an older woman with grey hair and glasses"],
    ["a woman wearing hoop earrings"],
    ["a man with a mustache"],
    ["a black and white portrait of a woman"],
]

MORPH_EXAMPLES = [
    ["a man with glasses and a beard", "a smiling woman with curly hair"],
    ["a young man smiling outdoors", "an old man with grey hair and glasses"],
    ["a woman with braids smiling", "a woman wearing a headscarf"],
    ["a young woman with freckles", "an older woman with short hair"],
    ["a man wearing a suit", "a man wearing a hoodie"],
]


def build_demo(engine: PortraitEngine) -> gr.Blocks:
    @_gpu_task(duration=90)
    def _run_generate(prompt_text: str, num_images: int, steps: int, guidance_scale: float, seed: int):
        return engine.generate(
            prompt=prompt_text,
            num_images=num_images,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )

    @_gpu_task(duration=90)
    def _run_generate_example(prompt_text: str):
        return engine.generate(
            prompt=prompt_text,
            num_images=DEFAULT_NUM_IMAGES,
            steps=DEFAULT_STEPS,
            guidance_scale=DEFAULT_GUIDANCE_SCALE,
            seed=42,
        )

    @_gpu_task(duration=120)
    def _run_morph(prompt_a: str, prompt_b: str, num_frames: int, steps: int, seed_a: int, seed_b: int):
        return engine.morph(
            prompt_a=prompt_a,
            prompt_b=prompt_b,
            num_frames=num_frames,
            steps=steps,
            seed_a=seed_a,
            seed_b=seed_b,
        )

    @_gpu_task(duration=120)
    def _run_morph_example(prompt_a: str, prompt_b: str):
        return engine.morph(
            prompt_a=prompt_a,
            prompt_b=prompt_b,
            num_frames=9,
            steps=24,
            seed_a=101,
            seed_b=202,
        )

    with gr.Blocks(title="PortraitFlow-DiT") as demo:
        gr.Markdown("# PortraitFlow-DiT")
        gr.Markdown("Text-to-image portrait generator (512x512). Type a description or tap an example below to generate image.")

        with gr.Tabs():
            with gr.Tab("Generate"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt = gr.Textbox(
                            label="Prompt",
                            lines=3,
                            value="",
                            placeholder="e.g. a man with glasses and a beard",
                        )
                        gen_btn = gr.Button("Generate", variant="primary")
                        with gr.Accordion("Options", open=False):
                            num_images = gr.Slider(1, 4, value=DEFAULT_NUM_IMAGES, step=1, label="Images")
                            steps = gr.Slider(12, 40, value=DEFAULT_STEPS, step=2, label="Steps")
                            guidance_scale = gr.Slider(1.0, 9.0, value=DEFAULT_GUIDANCE_SCALE, step=0.5, label="Guidance")
                            seed = gr.Number(value=42, precision=0, label="Seed")

                    with gr.Column(scale=2):
                        gallery = gr.Gallery(label="Generated Portraits", columns=2, height=560)

                gen_inputs = [prompt, num_images, steps, guidance_scale, seed]
                gen_btn.click(fn=_run_generate, inputs=gen_inputs, outputs=[gallery])
                prompt.submit(fn=_run_generate, inputs=gen_inputs, outputs=[gallery])

                gr.Examples(
                    label="Examples",
                    examples=GENERATE_EXAMPLES,
                    inputs=[prompt],
                    outputs=[gallery],
                    fn=_run_generate_example,
                    run_on_click=True,
                    cache_examples=False,
                )

            with gr.Tab("Morph"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt_a = gr.Textbox(
                            label="Start Prompt",
                            lines=2,
                            value=MORPH_EXAMPLES[0][0],
                            placeholder="e.g. a man with glasses and a beard",
                        )
                        prompt_b = gr.Textbox(
                            label="End Prompt",
                            lines=2,
                            value=MORPH_EXAMPLES[0][1],
                            placeholder="e.g. a smiling woman with curly hair",
                        )
                        morph_btn = gr.Button("Generate Morph", variant="primary")
                        with gr.Accordion("Options", open=False):
                            num_frames = gr.Slider(5, 16, value=9, step=1, label="Frames")
                            m_steps = gr.Slider(12, 36, value=24, step=2, label="Steps")
                            with gr.Row():
                                seed_a = gr.Number(value=101, precision=0, label="Seed A")
                                seed_b = gr.Number(value=202, precision=0, label="Seed B")

                    with gr.Column(scale=2):
                        morph_gallery = gr.Gallery(label="Frames", columns=5, height=320)
                        morph_video = gr.Video(label="Morph Video")

                morph_inputs = [prompt_a, prompt_b, num_frames, m_steps, seed_a, seed_b]
                morph_btn.click(fn=_run_morph, inputs=morph_inputs, outputs=[morph_gallery, morph_video])

                gr.Examples(
                    label="Examples",
                    examples=MORPH_EXAMPLES,
                    inputs=[prompt_a, prompt_b],
                    outputs=[morph_gallery, morph_video],
                    fn=_run_morph_example,
                    run_on_click=True,
                    cache_examples=False,
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch PortraitFlow-DiT Gradio app")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None, help="Hugging Face repo ID for best_ema.pt")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = parser.parse_args()

    ckpt = resolve_checkpoint_path(args.ckpt, hf_repo_id=args.hf_repo)
    print(f"Loading checkpoint from {ckpt}...")
    engine = PortraitEngine(ckpt)
    demo = build_demo(engine)
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
