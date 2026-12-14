"""One-command publisher to upload PortraitFlow-DiT weights and ZeroGPU Gradio Space to Hugging Face.

Usage (run on Colab where Drive is mounted, or locally if best_ema.pt is downloaded):
    export HF_TOKEN="hf_..."
    python scripts/publish_to_hf.py \
        --username YOUR_HF_USERNAME \
        --ckpt /content/drive/MyDrive/portrait_flow_dit/checkpoints/dit_b2_stage2_512/best_ema.pt \
        --stage1-ckpt /content/drive/MyDrive/portrait_flow_dit/checkpoints/dit_b2_stage1_256/best_ema.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


REPO_ROOT = Path(__file__).resolve().parent.parent


def publish(
    username: str,
    ckpt_path: Path,
    stage1_ckpt_path: Path | None = None,
    model_repo_name: str = "portrait-flow-dit",
    space_repo_name: str = "portrait-flow-dit-demo",
    token: str | None = None,
    private: bool = False,
) -> None:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Stage 2 checkpoint not found: {ckpt_path}")

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    model_repo_id = f"{username}/{model_repo_name}"
    space_repo_id = f"{username}/{space_repo_name}"

    # 1. Create and populate the Model Repository
    print(f"[1/2] Creating/updating Model Repo: https://huggingface.co/{model_repo_id}")
    api.create_repo(repo_id=model_repo_id, repo_type="model", private=private, exist_ok=True)

    uploads: list[tuple[Path, str]] = [
        (ckpt_path, "best_ema.pt"),
        (REPO_ROOT / "hf_space" / "MODEL_CARD.md", "README.md"),
        (REPO_ROOT / "configs" / "dit_b2_stage2_512.yaml", "config_stage2.yaml"),
        (REPO_ROOT / "assets" / "benchmark_results.json", "benchmark_results.json"),
        (REPO_ROOT / "assets" / "repa_ablation_curve.png", "repa_ablation_curve.png"),
        (REPO_ROOT / "assets" / "stage1_to_stage2_progress.png", "stage1_to_stage2_progress.png"),
    ]
    if stage1_ckpt_path and stage1_ckpt_path.exists():
        uploads.append((stage1_ckpt_path, "stage1_best_ema.pt"))

    for local_file, path_in_repo in uploads:
        if not local_file.exists():
            print(f"  Skipping missing optional file: {local_file}")
            continue
        print(f"  Uploading {local_file.name} -> {model_repo_id}/{path_in_repo}")
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=path_in_repo,
            repo_id=model_repo_id,
            repo_type="model",
        )

    # 2. Create and populate the Gradio ZeroGPU Space
    print(f"\n[2/2] Creating/updating Gradio Space: https://huggingface.co/spaces/{space_repo_id}")
    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=private,
        exist_ok=True,
    )

    # Point the Space automatically at the model repo we just uploaded
    api.add_space_variable(repo_id=space_repo_id, key="HF_MODEL_REPO", value=model_repo_id)
    api.add_space_variable(repo_id=space_repo_id, key="HF_MODEL_FILENAME", value="best_ema.pt")

    space_files = [
        (REPO_ROOT / "app.py", "app.py"),
        (REPO_ROOT / "hf_space" / "README.md", "README.md"),
        (REPO_ROOT / "hf_space" / "requirements.txt", "requirements.txt"),
        (REPO_ROOT / "hf_space" / "packages.txt", "packages.txt"),
    ]
    for local_file, path_in_repo in space_files:
        print(f"  Uploading {local_file} -> {space_repo_id}/{path_in_repo}")
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=path_in_repo,
            repo_id=space_repo_id,
            repo_type="space",
        )

    print(f"  Uploading src/ -> {space_repo_id}/src")
    api.upload_folder(
        folder_path=str(REPO_ROOT / "src"),
        path_in_repo="src",
        repo_id=space_repo_id,
        repo_type="space",
        ignore_patterns=["__pycache__/*", "*.pyc"],
    )

    print("\nDone!")
    print(f"  Model Repo : https://huggingface.co/{model_repo_id}")
    print(f"  Gradio App : https://huggingface.co/spaces/{space_repo_id}")
    print("Next: Open Space Settings -> Hardware -> select 'ZeroGPU' (NVIDIA H200 dynamic).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish PortraitFlow-DiT model and ZeroGPU Space to Hugging Face")
    parser.add_argument("--username", type=str, required=True, help="Your Hugging Face username or org")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/content/drive/MyDrive/portrait_flow_dit/checkpoints/dit_b2_stage2_512/best_ema.pt",
        help="Path to trained Stage 2 best_ema.pt checkpoint",
    )
    parser.add_argument(
        "--stage1-ckpt",
        type=str,
        default="/content/drive/MyDrive/portrait_flow_dit/checkpoints/dit_b2_stage1_256/best_ema.pt",
        help="Optional path to Stage 1 best_ema.pt checkpoint",
    )
    parser.add_argument("--model-repo-name", type=str, default="portrait-flow-dit")
    parser.add_argument("--space-repo-name", type=str, default="portrait-flow-dit-demo")
    parser.add_argument("--token", type=str, default=None, help="HF write token (or set HF_TOKEN env var)")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    publish(
        username=args.username,
        ckpt_path=Path(args.ckpt),
        stage1_ckpt_path=Path(args.stage1_ckpt) if args.stage1_ckpt else None,
        model_repo_name=args.model_repo_name,
        space_repo_name=args.space_repo_name,
        token=args.token,
        private=args.private,
    )


if __name__ == "__main__":
    main()
