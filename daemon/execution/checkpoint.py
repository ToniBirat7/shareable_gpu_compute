"""Save and restore intermediate job state using safetensors."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CHECKPOINT_MAX_AGE_S = 3600  # 1 hour


def _checkpoint_dir(cache_dir: Path, job_id: str) -> Path:
    d = cache_dir / "checkpoints" / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_checkpoint(
    job_id: str,
    layer_reached: int,
    activations: Any,
    cache_dir: Path,
) -> Path:
    import safetensors.torch as st

    d = _checkpoint_dir(cache_dir, job_id)
    tensor_path = d / "activations.safetensors"
    meta_path = d / "meta.json"

    st.save_file({"activations": activations.cpu()}, str(tensor_path))
    meta_path.write_text(
        json.dumps({"job_id": job_id, "layer_reached": layer_reached, "saved_at": time.time()})
    )
    logger.debug("Checkpoint saved for job %s at layer %d", job_id, layer_reached)
    return d


def load_checkpoint(job_id: str, cache_dir: Path) -> dict[str, Any] | None:
    import safetensors.torch as st

    d = cache_dir / "checkpoints" / job_id
    meta_path = d / "meta.json"
    tensor_path = d / "activations.safetensors"

    if not meta_path.exists() or not tensor_path.exists():
        return None

    meta = json.loads(meta_path.read_text())
    tensors = st.load_file(str(tensor_path))
    return {**meta, "activations": tensors["activations"]}


def prune_checkpoints(cache_dir: Path) -> None:
    checkpoint_root = cache_dir / "checkpoints"
    if not checkpoint_root.exists():
        return
    cutoff = time.time() - _CHECKPOINT_MAX_AGE_S
    for meta_path in checkpoint_root.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("saved_at", 0) < cutoff:
                import shutil

                shutil.rmtree(meta_path.parent)
                logger.debug("Pruned checkpoint %s", meta_path.parent.name)
        except Exception as exc:
            logger.warning("Could not prune checkpoint: %s", exc)
