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


DEFAULT_CKPT_CANDIDATES = (
    "/content/drive/MyDrive/portrait_flow_dit/checkpoints/dit_b2_stage2_512/best_ema.pt",
    "/content/drive/MyDrive/portrait_flow_dit/checkpoints/dit_b2_stage2_512/stage2_ema.pt",
    "/content/drive/MyDrive/portrait_flow_dit/checkpoints/dit_b2_stage1_256/best_ema.pt",
    "/content/drive/MyDrive/portrait_flow_dit/checkpoints/dit_b2_stage1_256/stage1_ema.pt",
    "./checkpoints/best_ema.pt",
)


def resolve_checkpoint_path(explicit_path: str | None = None) -> Path:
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
    raise FileNotFoundError(
        "No trained EMA checkpoint found. Pass --ckpt /path/to/best_ema.pt or set PORTRAIT_FLOW_CKPT."
    )


def _tensor_to_uint8_rgb(tensor: torch.Tensor) -> np.ndarray:
    arr = ((tensor.float().clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
    return arr.permute(0, 2, 3, 1).cpu().numpy()


def _write_mp4(frames: list[np.ndarray], fps: int = 10) -> str:
    raw = tempfile.NamedTemporaryFile(suffix="_raw.mp4", delete=False)
    raw.close()
    h, w, _ = frames[0].shape
    writer = cv2.VideoWriter(raw.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    # Transcode mp4v -> browser-playable H.264 (yuv420p) when ffmpeg is available (standard on Colab).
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


class PortraitStudioEngine:
    def __init__(self, ckpt_path: str | Path) -> None:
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

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        guidance_mode: str,
        guidance_scale: float,
        apg_eta: float,
        solver: str,
        steps: int,
        resolution: int,
        num_images: int,
        seed: int,
        save_trajectory: bool,
    ) -> tuple[list[Image.Image], str | None]:
        bsz = int(num_images)
        res = int(resolution)
        latent_hw = res // 8
        shift = 2.0 if res >= 512 else 1.0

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
            out = sample_flow_ode(
                self.model,
                noise,
                t5_c,
                mask_c,
                sig_c,
                t5_u,
                mask_u,
                sig_u,
                steps=int(steps),
                solver=solver,
                guidance_mode=guidance_mode,
                guidance_scale=float(guidance_scale),
                apg_eta=float(apg_eta),
                resolution_shift=shift,
                return_trajectory=bool(save_trajectory),
            )

        if save_trajectory:
            z0, traj = out
        else:
            z0, traj = out, None

        decoded = self.vae.decode(z0)
        rgb_imgs = _tensor_to_uint8_rgb(decoded)
        gallery = [Image.fromarray(arr) for arr in rgb_imgs]

        video_path = None
        if traj:
            # Decode first sample across ODE steps to visualize the rectified flow trajectory.
            frames = []
            for z_step in traj:
                img_step = self.vae.decode(z_step[:1].to(self.device, dtype=self.dtype))
                frames.append(_tensor_to_uint8_rgb(img_step)[0])
            video_path = _write_mp4(frames, fps=10)
        return gallery, video_path

    @torch.no_grad()
    def morph(
        self,
        prompt_a: str,
        prompt_b: str,
        seed_a: int,
        seed_b: int,
        num_frames: int,
        guidance_mode: str,
        guidance_scale: float,
        solver: str,
        steps: int,
        resolution: int,
    ) -> tuple[list[Image.Image], str]:
        n = int(num_frames)
        res = int(resolution)
        latent_hw = res // 8
        shift = 2.0 if res >= 512 else 1.0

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
                solver=solver,
                guidance_mode=guidance_mode,
                guidance_scale=float(guidance_scale),
                resolution_shift=shift,
            )

        decoded = self.vae.decode(z0)
        rgb_frames = list(_tensor_to_uint8_rgb(decoded))
        # Ping-pong loop for smoother viewing.
        loop_frames = rgb_frames + rgb_frames[-2:0:-1]
        video_path = _write_mp4(loop_frames, fps=8)
        return [Image.fromarray(f) for f in rgb_frames], video_path


def build_demo(engine: PortraitStudioEngine) -> gr.Blocks:
    default_res = int(engine.meta.get("resolution", 512))
    examples = [
        "Close-up portrait of a young woman with wavy auburn hair and green eyes, warm golden hour lighting, shallow depth of field.",
        "Candid daylight photograph of a middle-aged Black man with rectangular glasses and short locs smiling softly outdoors.",
        "Studio headshot of an elderly East Asian woman with silver hair in a neat bun, soft diffused key light.",
        "Editorial portrait of a bearded man in his thirties wearing a dark wool coat, directional side light, neutral gray background.",
    ]

    with gr.Blocks(title="PortraitFlow-DiT Studio") as demo:
        gr.Markdown("# PortraitFlow-DiT")
        gr.Markdown(
            "Custom PyTorch DiT-B/2 trained from scratch with Rectified Flow, DINOv2 REPA, "
            "16-channel FLUX.1 VAE, and dual non-OpenAI text encoders (Flan-T5-Large + SigLIP-2)."
        )

        with gr.Tabs():
            with gr.Tab("Generate"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt = gr.Textbox(
                            label="Prompt",
                            lines=3,
                            placeholder="Describe subject, age, expression, hair, eyewear, lighting, and background...",
                        )
                        with gr.Row():
                            guidance_mode = gr.Radio(["apg", "cfg"], value="apg", label="Guidance")
                            solver = gr.Radio(["heun", "euler"], value="heun", label="ODE Solver")
                        guidance_scale = gr.Slider(1.0, 10.0, value=5.0, step=0.25, label="Guidance Scale")
                        apg_eta = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="APG Parallel Weight (eta)")
                        steps = gr.Slider(10, 50, value=28, step=2, label="ODE Steps")
                        with gr.Row():
                            resolution = gr.Radio([256, 512], value=default_res, label="Resolution")
                            num_images = gr.Slider(1, 4, value=2, step=1, label="Images")
                        seed = gr.Number(value=2026, precision=0, label="Seed")
                        save_traj = gr.Checkbox(value=False, label="Render denoising trajectory video")
                        gen_btn = gr.Button("Generate", variant="primary")
                        gr.Examples(examples=[[e] for e in examples], inputs=[prompt])

                    with gr.Column(scale=2):
                        gallery = gr.Gallery(label="Portraits", columns=2, height=520)
                        traj_video = gr.Video(label="Denoising Trajectory")

                gen_btn.click(
                    fn=engine.generate,
                    inputs=[
                        prompt, guidance_mode, guidance_scale, apg_eta,
                        solver, steps, resolution, num_images, seed, save_traj,
                    ],
                    outputs=[gallery, traj_video],
                )

            with gr.Tab("Prompt Morphing (SLERP)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt_a = gr.Textbox(label="Start Prompt", lines=2, value=examples[0])
                        prompt_b = gr.Textbox(label="End Prompt", lines=2, value=examples[1])
                        with gr.Row():
                            seed_a = gr.Number(value=101, precision=0, label="Seed A")
                            seed_b = gr.Number(value=202, precision=0, label="Seed B")
                        num_frames = gr.Slider(5, 16, value=9, step=1, label="Frames")
                        m_guidance = gr.Radio(["apg", "cfg"], value="apg", label="Guidance")
                        m_scale = gr.Slider(1.0, 10.0, value=5.0, step=0.25, label="Guidance Scale")
                        m_solver = gr.Radio(["heun", "euler"], value="heun", label="ODE Solver")
                        m_steps = gr.Slider(10, 40, value=24, step=2, label="ODE Steps")
                        m_res = gr.Radio([256, 512], value=default_res, label="Resolution")
                        morph_btn = gr.Button("Render Morph", variant="primary")

                    with gr.Column(scale=2):
                        morph_gallery = gr.Gallery(label="Keyframes", columns=5, height=340)
                        morph_video = gr.Video(label="SLERP Morph Video")

                morph_btn.click(
                    fn=engine.morph,
                    inputs=[
                        prompt_a, prompt_b, seed_a, seed_b, num_frames,
                        m_guidance, m_scale, m_solver, m_steps, m_res,
                    ],
                    outputs=[morph_gallery, morph_video],
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch PortraitFlow-DiT Gradio Studio")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    ckpt = resolve_checkpoint_path(args.ckpt)
    print(f"Loading EMA checkpoint from {ckpt}...")
    engine = PortraitStudioEngine(ckpt)
    demo = build_demo(engine)
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
