import ast
import json
from pathlib import Path
from unittest import mock
import torch

from src.config import ModelConfig
from src.dataset import ShardedLatentDataset
from src.dit import PortraitDiT, RMSNorm
from src.train import load_latest_checkpoint, save_checkpoint_atomic


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_inception_extractor_keeps_transform_input_true():
    """Critical #1: inception_v3 with ImageNet-normalized inputs must keep transform_input=True."""
    src = (REPO_ROOT / "src" / "cache.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found_call = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "inception_v3":
            found_call = True
            kw_map = {kw.arg: kw.value for kw in node.keywords}
            if "transform_input" in kw_map:
                assert isinstance(kw_map["transform_input"], ast.Constant)
                assert kw_map["transform_input"].value is True
    assert found_call, "Expected inception_v3 call in src/cache.py"


def test_dit_cross_attention_branchless_and_zero_dynamo_breaks():
    """Important #1: branchless all-False mask guard with zero TorchDynamo data-dependent breaks."""
    cfg = ModelConfig(
        in_channels=16, patch_size=2, hidden_dim=64, depth=2,
        num_heads=4, mlp_hidden_dim=128, t5_dim=32, siglip_dim=32, base_grid=8,
    )
    model = PortraitDiT(cfg).eval()
    x = torch.randn(2, 16, 16, 16)
    t = torch.tensor([0.3, 0.7])
    t5 = torch.randn(2, 8, 32)
    # Row 1 has all-False mask to exercise degenerate guard branchlessly.
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    siglip = torch.randn(2, 32)

    out = model(x, t, t5, mask, siglip)
    assert torch.isfinite(out).all()

    explanation = torch._dynamo.explain(model)(x, t, t5, mask, siglip)
    assert explanation.graph_break_count == 0, (
        f"Expected 0 Dynamo graph breaks, got {explanation.graph_break_count}: {explanation.break_reasons}"
    )


def test_rmsnorm_preserves_bf16_and_rope_cached_in_fp32():
    """Important #2: RMSNorm must not upcast bf16 activations when weight is fp32; RoPE stays fp32."""
    norm = RMSNorm(64)  # fp32 weight (AMP training setup)
    x_bf16 = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    y = norm(x_bf16)
    assert y.dtype == torch.bfloat16

    cfg = ModelConfig(
        in_channels=16, patch_size=2, hidden_dim=64, depth=2,
        num_heads=4, mlp_hidden_dim=128, t5_dim=32, siglip_dim=32, base_grid=8,
    )
    model = PortraitDiT(cfg)
    cos, sin = model._get_rope(8, 8, device=torch.device("cpu"))
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32


def test_app_write_mp4_has_h264_browser_transcode():
    """Important #3: app._write_mp4 must transcode mp4v to browser-playable H.264 (libx264/yuv420p)."""
    src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "libx264" in src and "yuv420p" in src


def test_flux_vae_supports_chunked_batching_and_eval_cli_accepts_batch_size():
    """Important #4: FluxVAEWrapper must expose chunk_size sub-batching and src.eval CLI --batch-size."""
    from src.vae import FluxVAEWrapper
    import inspect

    enc_sig = inspect.signature(FluxVAEWrapper.encode)
    dec_sig = inspect.signature(FluxVAEWrapper.decode)
    assert "chunk_size" in enc_sig.parameters
    assert "chunk_size" in dec_sig.parameters

    eval_src = (REPO_ROOT / "src" / "eval.py").read_text(encoding="utf-8")
    assert "--batch-size" in eval_src


def test_save_checkpoint_atomic_writes_single_blob_and_pointer(tmp_path: Path):
    """Important #5: save_checkpoint_atomic must not write duplicate 2.6 GB latest.pt blobs."""
    ckpt_dir = tmp_path / "ckpts"
    state = {"epoch": 5, "global_step": 100}
    save_checkpoint_atomic(state, ckpt_dir / "epoch_0005.pt", keep_last=2)

    assert (ckpt_dir / "epoch_0005.pt").exists()
    assert not (ckpt_dir / "latest.pt").exists(), "Should use lightweight pointer instead of duplicating blob"
    assert (ckpt_dir / "latest.json").exists()
    latest = load_latest_checkpoint(ckpt_dir)
    assert latest == ckpt_dir / "epoch_0005.pt"


def test_sharded_dataset_len_uses_manifest_without_loading_shards(tmp_path: Path):
    """Important #6 (re-graded): __len__ must read manifest.json instead of torch.load on 54 shards."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    (shard_dir / "stage1_shard_0000.pt").write_bytes(b"placeholder")
    (shard_dir / "stage1_shard_0001.pt").write_bytes(b"placeholder")
    (shard_dir / "manifest.json").write_text(
        json.dumps({"total_train_samples": 4096, "stage1_samples": 4096}),
        encoding="utf-8",
    )

    ds = ShardedLatentDataset(shard_dir, stage=1, shuffle_shards=False)
    with mock.patch("torch.load", side_effect=AssertionError("Should not torch.load shards for __len__")):
        assert len(ds) == 4096
