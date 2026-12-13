from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


class ShardedLatentDataset(IterableDataset):
    """Memory-efficient shard-buffered dataset over precomputed Stage 1 or Stage 2 shards."""

    def __init__(
        self,
        shard_dir: str | Path,
        stage: int = 1,
        shuffle_shards: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        self.shard_dir = Path(shard_dir)
        self.stage = stage
        self.shuffle_shards = shuffle_shards
        self.seed = int(seed)
        self.epoch = 0

        self.shard_paths = sorted(self.shard_dir.glob(f"stage{stage}_shard_*.pt"))
        if not self.shard_paths:
            raise FileNotFoundError(
                f"No stage{stage}_shard_*.pt files found in {self.shard_dir}"
            )
        self._latent_key = "latents_256" if stage == 1 else "latents_512"
        self._length: int | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self._length is None:
            manifest_path = self.shard_dir / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    key = f"stage{self.stage}_samples"
                    val = manifest.get(key) or manifest.get("total_train_samples")
                    if isinstance(val, int) and val > 0:
                        self._length = val
                        return self._length
                except (ValueError, OSError):
                    pass
            total = 0
            for path in self.shard_paths:
                shard = torch.load(path, map_location="cpu", weights_only=False)
                total += len(shard["prompts"])
            self._length = total
        return self._length

    def __iter__(self) -> Iterator[dict]:
        worker = get_worker_info()
        shards = list(self.shard_paths)
        rng = np.random.default_rng(self.seed + self.epoch)

        if self.shuffle_shards:
            order = rng.permutation(len(shards))
            shards = [shards[int(i)] for i in order]

        if worker is not None:
            shards = shards[worker.id :: worker.num_workers]
            rng = np.random.default_rng(self.seed + self.epoch * 1009 + worker.id)

        for shard_path in shards:
            shard = torch.load(shard_path, map_location="cpu", weights_only=False)
            latents = shard[self._latent_key]
            prompts = shard["prompts"]
            sources = shard["sources"]
            n = len(prompts)
            indices = rng.permutation(n) if self.shuffle_shards else np.arange(n)

            if self.stage == 1:
                dino_q = shard["dino_q"]
                dino_scale = shard["dino_scale"]
                for idx in indices:
                    i = int(idx)
                    yield {
                        "latent": latents[i],
                        "dino_q": dino_q[i],
                        "dino_scale": dino_scale[i],
                        "prompt": prompts[i],
                        "source": sources[i],
                    }
            else:
                for idx in indices:
                    i = int(idx)
                    yield {
                        "latent": latents[i],
                        "prompt": prompts[i],
                        "source": sources[i],
                    }
