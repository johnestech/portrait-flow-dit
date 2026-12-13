from __future__ import annotations

import torch


def normalize_flux_latent(
    z: torch.Tensor,
    shift: float = 0.1159,
    scale: float = 0.3611,
) -> torch.Tensor:
    return (z - shift) * scale


def denormalize_flux_latent(
    z: torch.Tensor,
    shift: float = 0.1159,
    scale: float = 0.3611,
) -> torch.Tensor:
    return z / scale + shift


class FluxVAEWrapper:
    """Frozen wrapper around the ungated 16-channel f8 FLUX.1 AutoencoderKL."""

    def __init__(
        self,
        repo_id: str = "diffusers/FLUX.1-vae",
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from diffusers import AutoencoderKL

        self.repo_id = repo_id
        self.device = torch.device(device)
        self.dtype = dtype
        self.vae = AutoencoderKL.from_pretrained(repo_id, torch_dtype=dtype).to(self.device)
        self.vae.requires_grad_(False)
        self.vae.eval()

        self.shift_factor = float(getattr(self.vae.config, "shift_factor", 0.1159) or 0.1159)
        self.scaling_factor = float(getattr(self.vae.config, "scaling_factor", 0.3611) or 0.3611)

    @torch.no_grad()
    def encode(self, images: torch.Tensor, sample_posterior: bool = True) -> torch.Tensor:
        """Encode [-1, 1] RGB images [B, 3, H, W] to normalized [B, 16, H/8, W/8] latents."""
        x = images.to(device=self.device, dtype=self.dtype)
        dist = self.vae.encode(x).latent_dist
        z = dist.sample() if sample_posterior else dist.mode()
        return normalize_flux_latent(z, shift=self.shift_factor, scale=self.scaling_factor)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode normalized [B, 16, H/8, W/8] latents to [-1, 1] RGB images [B, 3, H, W]."""
        z = denormalize_flux_latent(
            latents.to(device=self.device, dtype=self.dtype),
            shift=self.shift_factor,
            scale=self.scaling_factor,
        )
        decoded = self.vae.decode(z).sample
        return decoded.clamp(-1.0, 1.0)
