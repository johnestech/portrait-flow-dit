from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any
import yaml


@dataclass
class ModelConfig:
    in_channels: int = 16
    patch_size: int = 2
    hidden_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_hidden_dim: int = 2048
    t5_dim: int = 1024
    siglip_dim: int = 768
    base_grid: int = 16
    rope_theta: float = 10000.0


@dataclass
class FlowConfig:
    logit_mean: float = 0.0
    logit_std: float = 1.0
    resolution_shift: float = 1.0
    t_eps: float = 1e-4


@dataclass
class RepaConfig:
    enabled: bool = True
    layer_idx: int = 4
    projector_hidden_dim: int = 2048
    target_dim: int = 768
    weight: float = 0.5
    anneal_start_frac: float = 0.85


@dataclass
class DataConfig:
    drive_root: str = "/content/drive/MyDrive/portrait_flow_dit"
    local_cache_dir: str = "/content/cache/shards"
    stage_shards_to_local: bool = True
    shard_size: int = 2048
    ffhq_repo: str = "Ryan-sjtu/ffhq512-caption"
    ffhq_recaption_repo: str = "AbstractPhil/ffhq-recaptioned"
    sfhq_kaggle_slug: str = "selfishgene/sfhq-t2i-synthetic-faces-from-text-2-image-models"
    ffhq_val_count: int = 2000
    sfhq_total_count: int = 44000
    sfhq_val_count: int = 2000
    vae_repo: str = "diffusers/FLUX.1-vae"
    vae_shift_factor: float = 0.1159
    vae_scaling_factor: float = 0.3611
    t5_repo: str = "google/flan-t5-large"
    t5_max_length: int = 128
    siglip_repo: str = "google/siglip2-base-patch16-256"
    dinov2_repo: str = "facebook/dinov2-base"
    cfg_drop_prob: float = 0.10
    num_workers: int = 4


@dataclass
class TrainConfig:
    run_name: str = "dit_b2_stage1_256"
    stage: int = 1
    resolution: int = 256
    epochs: int = 70
    batch_size: int = 128
    grad_accum_steps: int = 1
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 1500
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    max_grad_norm: float = 1.0
    ema_decay: float = 0.9995
    ema_warmup_steps: int = 1000
    seed: int = 42
    use_bf16: bool = True
    use_compile: bool = True
    save_every_epochs: int = 5
    keep_last_checkpoints: int = 2
    grid_every_epochs: int = 5
    eval_every_epochs: int = 5
    eval_num_samples: int = 256
    ablation_eval_epochs: list[int] = field(default_factory=lambda: [3, 6, 9, 12, 15])
    ablation_eval_samples: int = 500
    init_from_ema_path: str | None = None


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    repa: RepaConfig = field(default_factory=RepaConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _coerce_field(section_cls: type, key: str, value: Any) -> Any:
    if section_cls is TrainConfig and key == "betas" and isinstance(value, (list, tuple)):
        return (float(value[0]), float(value[1]))
    # PyYAML 1.1 parses scientific notation without a decimal point (e.g. "5e-5") as str.
    default_val = getattr(section_cls(), key)
    if isinstance(default_val, float) and isinstance(value, (str, int)):
        return float(value)
    if isinstance(default_val, int) and not isinstance(default_val, bool) and isinstance(value, str):
        return int(value)
    return value


def _build_section(section_cls: type, raw: dict[str, Any] | None) -> Any:
    if not raw:
        return section_cls()
    valid = {f.name for f in fields(section_cls)}
    unknown = set(raw.keys()) - valid
    if unknown:
        raise ValueError(f"Unknown keys for {section_cls.__name__}: {sorted(unknown)}")
    kwargs = {k: _coerce_field(section_cls, k, v) for k, v in raw.items()}
    return section_cls(**kwargs)


def _apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must use key=value syntax, got: {item!r}")
        dotted_key, raw_val = item.split("=", 1)
        parts = dotted_key.strip().split(".")
        if len(parts) != 2:
            raise ValueError(f"Override key must be section.field, got: {dotted_key!r}")
        section, key = parts
        raw.setdefault(section, {})
        raw[section][key] = yaml.safe_load(raw_val)
    return raw


def load_config(yaml_path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if overrides:
        raw = _apply_overrides(raw, overrides)
    return ExperimentConfig(
        model=_build_section(ModelConfig, raw.get("model")),
        flow=_build_section(FlowConfig, raw.get("flow")),
        repa=_build_section(RepaConfig, raw.get("repa")),
        data=_build_section(DataConfig, raw.get("data")),
        train=_build_section(TrainConfig, raw.get("train")),
    )


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    data = asdict(cfg)
    data["train"]["betas"] = list(cfg.train.betas)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
