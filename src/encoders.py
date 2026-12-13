from __future__ import annotations

import random
import torch
import torch.nn.functional as F


def apply_cfg_dropout(
    prompts: list[str],
    drop_prob: float,
    rng: random.Random | None = None,
) -> list[str]:
    """Replace each prompt with '' independently with probability drop_prob for CFG training."""
    if drop_prob <= 0.0:
        return list(prompts)
    rand_fn = rng.random if rng is not None else random.random
    return ["" if rand_fn() < drop_prob else p for p in prompts]


def _extract_feature_tensor(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    return output[0]


class DualTextEncoder:
    """Frozen non-OpenAI dual text conditioning: Flan-T5-Large (sequence) + SigLIP-2 (pooled)."""

    def __init__(
        self,
        t5_repo: str = "google/flan-t5-large",
        siglip_repo: str = "google/siglip2-base-patch16-256",
        max_t5_length: int = 128,
        siglip_max_length: int = 64,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer, T5EncoderModel

        self.device = torch.device(device)
        self.dtype = dtype
        self.max_t5_length = int(max_t5_length)
        self.siglip_max_length = int(siglip_max_length)

        self.t5_tokenizer = AutoTokenizer.from_pretrained(t5_repo)
        self.t5_encoder = T5EncoderModel.from_pretrained(t5_repo, torch_dtype=dtype).to(self.device)
        self.t5_encoder.requires_grad_(False)
        self.t5_encoder.eval()

        self.siglip_tokenizer = AutoTokenizer.from_pretrained(siglip_repo)
        self.siglip_model = AutoModel.from_pretrained(siglip_repo, torch_dtype=dtype).to(self.device)
        self.siglip_model.requires_grad_(False)
        self.siglip_model.eval()

        # Precompute empty-string embeddings once for both CFG dropout and inference uncond branch.
        self._uncond_t5, self._uncond_mask, self._uncond_siglip = self._encode_raw([""])

    @torch.no_grad()
    def _encode_raw(
        self,
        prompts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t5_inputs = self.t5_tokenizer(
            prompts,
            padding="max_length",
            max_length=self.max_t5_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        t5_hidden = self.t5_encoder(
            input_ids=t5_inputs.input_ids,
            attention_mask=t5_inputs.attention_mask,
        ).last_hidden_state
        t5_mask = t5_inputs.attention_mask.to(dtype=torch.bool)

        # SigLIP-2 was trained on lowercased prompts with max_length=64.
        siglip_prompts = [p.lower() for p in prompts]
        siglip_inputs = self.siglip_tokenizer(
            siglip_prompts,
            padding="max_length",
            max_length=self.siglip_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        siglip_out = self.siglip_model.get_text_features(**siglip_inputs)
        siglip_pooled = _extract_feature_tensor(siglip_out)
        siglip_pooled = F.normalize(siglip_pooled.float(), dim=-1, eps=1e-6).to(dtype=self.dtype)

        return t5_hidden.to(dtype=self.dtype), t5_mask, siglip_pooled

    @torch.no_grad()
    def get_uncond_embeddings(
        self,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self._uncond_t5.expand(batch_size, -1, -1),
            self._uncond_mask.expand(batch_size, -1),
            self._uncond_siglip.expand(batch_size, -1),
        )

    @torch.no_grad()
    def encode(
        self,
        prompts: list[str],
        cfg_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        effective = apply_cfg_dropout(prompts, cfg_drop_prob, rng=rng)
        return self._encode_raw(effective)
