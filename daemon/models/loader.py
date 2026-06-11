"""Quantized model loading — Phase 1 stub, full impl in issue #5."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SUPPORTED_MODELS: dict[str, dict[str, Any]] = {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "total_layers": 22,
        "bytes_per_layer_gb": 0.05,
        "min_vram_gb": 1.2,
    },
    "meta-llama/Llama-2-7b-hf": {
        "total_layers": 32,
        "bytes_per_layer_gb": 0.22,
        "min_vram_gb": 4.5,
    },
}


def load_quantized_model(
    model_name: str,
    quantization: str = "4bit",
    cache_dir: Path | None = None,
    device: str = "cuda",
) -> tuple[Any, Any]:
    """Load a HuggingFace model with bitsandbytes quantization.

    Returns (model, tokenizer). Caches to cache_dir to avoid re-downloads.
    """
    import torch
    from transformers import (  # type: ignore[import]
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_name}. Supported: {list(SUPPORTED_MODELS)}")

    bnb_config = None
    if quantization == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif quantization == "8bit":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    logger.info("Loading %s (quantization=%s) ...", model_name, quantization)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, cache_dir=str(cache_dir) if cache_dir else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map={"": device},
        torch_dtype=torch.bfloat16,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    logger.info("Model loaded: %s", model_name)
    return model, tokenizer
