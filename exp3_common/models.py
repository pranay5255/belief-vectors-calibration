"""Unified 19+ model registry, compatibility checks, loaders, and backbone inspection for RTX 4090 runs."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Any

import torch

try:
    from packaging.version import Version
except ImportError:  # pragma: no cover - lightweight fallback
    def Version(v: str) -> tuple[int, ...]:  # type: ignore[misc]
        parts = []
        for tok in v.split("."):
            digits = "".join(ch for ch in tok if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        return tuple(parts)


@dataclass
class BackboneInfo:
    """Architecture-agnostic handles to decoder blocks, final norm, and LM head."""

    layers: Any
    final_norm: Any
    lm_head: Any
    num_layers: int
    hidden_size: int
    is_looped: bool = False
    num_loops: int = 1


# =============================================================================
# UNIFIED SHARED MODEL REGISTRY (8 Cached Repo + 11 New + Optional Gemma-4 Base)
# =============================================================================
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    # --- Existing Experiment 1 + 2 Cached Checkpoints (8) ---
    "q25_0p5_it": {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "family": "Qwen2.5",
        "stage": "instruct",
        "params_b": 0.5,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.45.0",
        "batch_size_4090": 32,
        "gated": False,
        "low_factual_recall_warning": True,
    },
    "q25_1p5_it": {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "family": "Qwen2.5",
        "stage": "instruct",
        "params_b": 1.5,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.45.0",
        "batch_size_4090": 32,
        "gated": False,
    },
    "q25_3_it": {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "family": "Qwen2.5",
        "stage": "instruct",
        "params_b": 3.0,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.45.0",
        "batch_size_4090": 32,
        "gated": False,
    },
    "q25_7_it": {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "family": "Qwen2.5",
        "stage": "instruct",
        "params_b": 7.6,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.45.0",
        "batch_size_4090": 32,
        "gated": False,
    },
    "q25_7_base": {
        "repo_id": "Qwen/Qwen2.5-7B",
        "family": "Qwen2.5",
        "stage": "base",
        "params_b": 7.6,
        "default_format": "completion",
        "is_base": True,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.45.0",
        "batch_size_4090": 32,
        "gated": False,
    },
    "g3_270m_it": {
        "repo_id": "google/gemma-3-270m-it",
        "family": "Gemma3",
        "stage": "instruct",
        "params_b": 0.27,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "eager",
        "fp16_safe": False,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.50.0",
        "batch_size_4090": 32,
        "gated": True,
        "low_factual_recall_warning": True,
    },
    "g3_1b_it": {
        "repo_id": "google/gemma-3-1b-it",
        "family": "Gemma3",
        "stage": "instruct",
        "params_b": 1.0,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "eager",
        "fp16_safe": False,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.50.0",
        "batch_size_4090": 32,
        "gated": True,
    },
    "g3_4b_it": {
        "repo_id": "google/gemma-3-4b-it",
        "family": "Gemma3",
        "stage": "instruct",
        "params_b": 4.3,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "gemma3_multimodal",
        "trust_remote_code": False,
        "attn_impl": "eager",
        "fp16_safe": False,  # Stage 1 proved coord 443 hits ~100,352 > FP16 max 65,504
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.50.0",
        "batch_size_4090": 32,
        "gated": True,
    },
    # --- New Non-OLMo Models (4 Core + Optional Gemma-4 Base) ---
    "g4_e4b_it": {
        "repo_id": "google/gemma-4-E4B-it",
        "family": "Gemma4",
        "stage": "instruct",
        "params_b": 8.0,  # ~4.5B effective compute, ~8B total w/ PLE embeddings
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": True,
        "think_prefill_closed": None,
        "loader_class": "multimodal_lm",
        "trust_remote_code": False,
        "attn_impl": "eager",
        "fp16_safe": False,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "5.5.0",
        "batch_size_4090": 16,
        "gated": True,
    },
    "g4_e4b_base": {
        "repo_id": "google/gemma-4-E4B",
        "family": "Gemma4",
        "stage": "base",
        "params_b": 8.0,
        "default_format": "completion",
        "is_base": True,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "multimodal_lm",
        "trust_remote_code": False,
        "attn_impl": "eager",
        "fp16_safe": False,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "5.5.0",
        "batch_size_4090": 16,
        "gated": True,
    },
    "q35_4b": {
        "repo_id": "Qwen/Qwen3.5-4B",
        "family": "Qwen3.5",
        "stage": "instruct",
        "params_b": 4.5,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": True,
        "think_prefill_closed": None,
        "loader_class": "multimodal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "5.2.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    "nb42_3b_if": {
        "repo_id": "Nanbeige/Nanbeige4.2-3B",
        "family": "Nanbeige4.2",
        "stage": "instruct",
        "params_b": 4.2,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": True,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": True,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": True,
        "num_loops": 2,
        "min_transformers": "4.50.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    "nb42_3b_base": {
        "repo_id": "Nanbeige/Nanbeige4.2-3B-Base",
        "family": "Nanbeige4.2",
        "stage": "base",
        "params_b": 4.2,
        "default_format": "completion",
        "is_base": True,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": True,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": True,
        "num_loops": 2,
        "min_transformers": "4.50.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    # --- New OLMo-3 7B Training-Stage Ladder (7 Checkpoints) ---
    "olmo3_7b_base": {
        "repo_id": "allenai/Olmo-3-1025-7B",
        "family": "OLMo3",
        "stage": "base",
        "params_b": 7.3,
        "default_format": "completion",
        "is_base": True,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.57.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    "olmo3_7b_it_sft": {
        "repo_id": "allenai/Olmo-3-7B-Instruct-SFT",
        "family": "OLMo3",
        "stage": "instruct_sft",
        "params_b": 7.3,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.57.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    "olmo3_7b_it_dpo": {
        "repo_id": "allenai/Olmo-3-7B-Instruct-DPO",
        "family": "OLMo3",
        "stage": "instruct_dpo",
        "params_b": 7.3,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.57.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    "olmo3_7b_it": {
        "repo_id": "allenai/Olmo-3-7B-Instruct",
        "family": "OLMo3",
        "stage": "instruct_rl",
        "params_b": 7.3,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": False,
        "supports_enable_thinking": False,
        "think_prefill_closed": None,
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.57.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    "olmo3_7b_think_sft": {
        "repo_id": "allenai/Olmo-3-7B-Think-SFT",
        "family": "OLMo3",
        "stage": "think_sft",
        "params_b": 7.3,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": True,
        "supports_enable_thinking": False,
        "think_prefill_closed": "<think>\n</think>\n",
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.57.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    "olmo3_7b_think_dpo": {
        "repo_id": "allenai/Olmo-3-7B-Think-DPO",
        "family": "OLMo3",
        "stage": "think_dpo",
        "params_b": 7.3,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": True,
        "supports_enable_thinking": False,
        "think_prefill_closed": "<think>\n</think>\n",
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.57.0",
        "batch_size_4090": 24,
        "gated": False,
    },
    "olmo3_7b_think": {
        "repo_id": "allenai/Olmo-3-7B-Think",
        "family": "OLMo3",
        "stage": "think_rl",
        "params_b": 7.3,
        "default_format": "chat",
        "is_base": False,
        "is_think_model": True,
        "supports_enable_thinking": False,
        "think_prefill_closed": "<think>\n</think>\n",
        "loader_class": "causal_lm",
        "trust_remote_code": False,
        "attn_impl": "sdpa",
        "fp16_safe": True,
        "is_looped": False,
        "num_loops": 1,
        "min_transformers": "4.57.0",
        "batch_size_4090": 24,
        "gated": False,
    },
}


MODEL_PRESETS: dict[str, list[str]] = {
    "smoke_1": ["q25_3_it"],
    "exp2_core": ["q25_7_it", "g3_4b_it", "q25_7_base"],
    "repo_8": [
        "q25_0p5_it",
        "q25_1p5_it",
        "q25_3_it",
        "q25_7_it",
        "q25_7_base",
        "g3_270m_it",
        "g3_1b_it",
        "g3_4b_it",
    ],
    "olmo3_ladder": [
        "olmo3_7b_base",
        "olmo3_7b_it_sft",
        "olmo3_7b_it_dpo",
        "olmo3_7b_it",
        "olmo3_7b_think_sft",
        "olmo3_7b_think_dpo",
        "olmo3_7b_think",
    ],
    "new_11": [
        "g4_e4b_it",
        "q35_4b",
        "nb42_3b_if",
        "nb42_3b_base",
        "olmo3_7b_base",
        "olmo3_7b_it_sft",
        "olmo3_7b_it_dpo",
        "olmo3_7b_it",
        "olmo3_7b_think_sft",
        "olmo3_7b_think_dpo",
        "olmo3_7b_think",
    ],
    "shared_14": [
        "q25_7_it",
        "g3_4b_it",
        "q25_7_base",
        "g4_e4b_it",
        "q35_4b",
        "nb42_3b_if",
        "nb42_3b_base",
        "olmo3_7b_base",
        "olmo3_7b_it_sft",
        "olmo3_7b_it_dpo",
        "olmo3_7b_it",
        "olmo3_7b_think_sft",
        "olmo3_7b_think_dpo",
        "olmo3_7b_think",
    ],
    "shared_19": [
        "q25_0p5_it",
        "q25_1p5_it",
        "q25_3_it",
        "q25_7_it",
        "q25_7_base",
        "g3_270m_it",
        "g3_1b_it",
        "g3_4b_it",
        "g4_e4b_it",
        "q35_4b",
        "nb42_3b_if",
        "nb42_3b_base",
        "olmo3_7b_base",
        "olmo3_7b_it_sft",
        "olmo3_7b_it_dpo",
        "olmo3_7b_it",
        "olmo3_7b_think_sft",
        "olmo3_7b_think_dpo",
        "olmo3_7b_think",
    ],
    "t457_env": [
        "q25_0p5_it",
        "q25_1p5_it",
        "q25_3_it",
        "q25_7_it",
        "q25_7_base",
        "g3_270m_it",
        "g3_1b_it",
        "g3_4b_it",
        "nb42_3b_if",
        "nb42_3b_base",
        "olmo3_7b_base",
        "olmo3_7b_it_sft",
        "olmo3_7b_it_dpo",
        "olmo3_7b_it",
        "olmo3_7b_think_sft",
        "olmo3_7b_think_dpo",
        "olmo3_7b_think",
    ],
    "t5_env": ["q35_4b", "g4_e4b_it"],
}


def resolve_model_list(preset: str, custom_models: list[str] | None = None) -> list[str]:
    """Resolve a preset name or explicit custom list into validated registry keys."""
    if preset == "custom":
        keys = list(custom_models or [])
    else:
        if preset not in MODEL_PRESETS:
            raise ValueError(f"Unknown MODEL_PRESET={preset!r}. Options: {sorted(MODEL_PRESETS.keys())}")
        keys = list(MODEL_PRESETS[preset])
    unknown = [k for k in keys if k not in MODEL_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown model keys: {unknown}. Valid keys: {sorted(MODEL_REGISTRY.keys())}")
    return keys


def check_model_compatibility(model_key: str) -> tuple[bool, str]:
    """Check whether the currently installed `transformers` version supports `model_key`."""
    import transformers

    spec = MODEL_REGISTRY[model_key]
    installed = transformers.__version__
    required = spec.get("min_transformers", "4.45.0")
    if Version(installed) < Version(required):
        return (
            False,
            f"Requires transformers>={required}, installed {installed} ({spec['repo_id']})",
        )
    return True, f"OK (transformers {installed} >= {required})"


def hf_download_commands(model_keys: list[str], hf_bin: str = "hf") -> list[str]:
    """Return copy-pasteable `hf download` CLI commands for all requested models."""
    seen: set[str] = set()
    cmds: list[str] = []
    for key in model_keys:
        repo = MODEL_REGISTRY[key]["repo_id"]
        if repo not in seen:
            seen.add(repo)
            cmds.append(f"{hf_bin} download {repo}")
    return cmds


def _resolve_dtype(spec: dict[str, Any], requested: str = "auto") -> torch.dtype:
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float16":
        return torch.float16
    if requested == "float32":
        return torch.float32
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    if bf16_ok:
        return torch.bfloat16
    if spec.get("fp16_safe", True):
        return torch.float16
    # Gemma-3/4 massive-activation safety fallback when running on non-BF16 GPUs
    return torch.float32


def _patch_transformers_cache_compat() -> None:
    """Restore deprecated `Cache.get_max_length` / `get_usable_length` shims for custom-code models.

    Needed by `Nanbeige/Nanbeige4.2-3B*` (`modeling_nanbeige.py`, authored for transformers 4.42)
    when running under transformers >= 4.49 / 4.57+.
    """
    from transformers.cache_utils import Cache, DynamicCache

    if not hasattr(Cache, "get_max_length"):
        def _compat_get_max_length(self: Any, layer_idx: int = 0) -> int | None:
            if hasattr(self, "get_max_cache_shape"):
                val = self.get_max_cache_shape(layer_idx)
                return None if (val is None or int(val) < 0) else int(val)
            return None

        Cache.get_max_length = _compat_get_max_length  # type: ignore[attr-defined]
        if not hasattr(DynamicCache, "get_max_length"):
            DynamicCache.get_max_length = _compat_get_max_length  # type: ignore[attr-defined]

    if not hasattr(Cache, "get_usable_length"):
        def _compat_get_usable_length(self: Any, new_seq_length: int, layer_idx: int = 0) -> int:
            max_len = self.get_max_length(layer_idx)
            prev_len = self.get_seq_length(layer_idx)
            if max_len is not None and prev_len + new_seq_length > max_len:
                return max_len - new_seq_length
            return prev_len

        Cache.get_usable_length = _compat_get_usable_length  # type: ignore[attr-defined]


def load_model_and_tokenizer(
    model_key: str,
    dtype: str = "auto",
    device: str = "cuda:0",
    local_files_only: bool = False,
    hf_token: str | None = None,
) -> tuple[Any, Any, torch.dtype]:
    """Load any registered model and its tokenizer on a single RTX 4090 in BF16."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _patch_transformers_cache_compat()
    spec = MODEL_REGISTRY[model_key]
    ok, msg = check_model_compatibility(model_key)
    if not ok:
        raise RuntimeError(f"Incompatible transformers for {model_key}: {msg}")

    repo = spec["repo_id"]
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    trust = bool(spec.get("trust_remote_code", False))
    torch_dtype = _resolve_dtype(spec, dtype)
    attn_impl = spec.get("attn_impl", "sdpa")
    loader_class = spec.get("loader_class", "causal_lm")

    common_tok_kw = {
        "token": token,
        "trust_remote_code": trust,
        "local_files_only": local_files_only,
    }
    tokenizer = AutoTokenizer.from_pretrained(repo, **common_tok_kw)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map: Any = {"": device} if torch.cuda.is_available() else "cpu"
    model_kw: dict[str, Any] = {
        "token": token,
        "trust_remote_code": trust,
        "local_files_only": local_files_only,
        "dtype": torch_dtype,
        "device_map": device_map,
        "attn_implementation": attn_impl,
    }

    def _try_load(cls: Any) -> Any:
        try:
            return cls.from_pretrained(repo, **model_kw)
        except TypeError:
            # Older transformers versions use torch_dtype instead of dtype
            kw2 = dict(model_kw)
            kw2["torch_dtype"] = kw2.pop("dtype")
            return cls.from_pretrained(repo, **kw2)

    if loader_class == "gemma3_multimodal":
        from transformers import Gemma3ForConditionalGeneration

        model = _try_load(Gemma3ForConditionalGeneration)
    elif loader_class == "multimodal_lm":
        # Gemma-4 E4B & Qwen3.5-4B in transformers>=5.x
        loaded = None
        for cls_name in (
            "AutoModelForMultimodalLM",
            "AutoModelForImageTextToText",
            "AutoModelForCausalLM",
        ):
            cls = getattr(transformers, cls_name, None)
            if cls is None:
                continue
            try:
                loaded = _try_load(cls)
                break
            except Exception:
                continue
        if loaded is None:
            raise RuntimeError(f"Could not load multimodal model {repo} with transformers {transformers.__version__}")
        model = loaded
    else:
        model = _try_load(AutoModelForCausalLM)

    model.eval()
    return model, tokenizer, torch_dtype


def unload_model(model: Any) -> None:
    """Release GPU VRAM cleanly between models."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_backbone_modules(model: Any, model_key: str | None = None) -> BackboneInfo:
    """Resolve (layers, final_norm, lm_head, num_layers, hidden_size) across all 19 architectures."""
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)

    # Locate text decoder backbone across standard CausalLM & multimodal wrappers
    backbone = None
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        backbone = lm.model if hasattr(lm, "model") and hasattr(lm.model, "layers") else lm
    elif hasattr(model, "language_model"):
        lm = model.language_model
        backbone = lm.model if hasattr(lm, "model") and hasattr(lm.model, "layers") else lm
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        backbone = model.model
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        backbone = model.transformer

    if backbone is None:
        raise TypeError(f"Unsupported model backbone layout: {type(model).__name__}")

    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = getattr(backbone, "h", None)
    if layers is None:
        raise TypeError(f"Could not locate decoder layers on {type(backbone).__name__}")

    final_norm = getattr(backbone, "norm", None) or getattr(backbone, "final_layernorm", None) or getattr(backbone, "ln_f", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
        lm_head = model.language_model.lm_head
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()

    num_layers = int(len(layers))
    hidden_size = int(getattr(text_cfg, "hidden_size", getattr(text_cfg, "d_model", 0)))

    # Looped Transformer detection (e.g., Nanbeige4.2-3B reuses physical layers across 2 passes;
    # if custom code already unrolls layers into >=36 distinct modules, treat as unrolled).
    reg_spec = MODEL_REGISTRY.get(model_key or "", {})
    cfg_loops = (
        getattr(text_cfg, "num_loops", None)
        or getattr(text_cfg, "loop_count", None)
        or getattr(text_cfg, "num_recurrent_steps", None)
    )
    if cfg_loops is not None:
        num_loops = int(cfg_loops)
        is_looped = num_loops > 1
    elif reg_spec.get("is_looped", False) and num_layers < 36:
        num_loops = int(reg_spec.get("num_loops", 2))
        is_looped = num_loops > 1
    else:
        num_loops = 1
        is_looped = False

    return BackboneInfo(
        layers=layers,
        final_norm=final_norm,
        lm_head=lm_head,
        num_layers=num_layers,
        hidden_size=hidden_size,
        is_looped=is_looped,
        num_loops=num_loops,
    )


def get_input_device(model: Any) -> torch.device:
    """Return the device holding input embeddings (safe for both single-GPU and device_map='auto')."""
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        first_dev = next(iter(model.hf_device_map.values()))
        if isinstance(first_dev, int):
            return torch.device(f"cuda:{first_dev}")
        return torch.device(str(first_dev))
    return next(model.parameters()).device


def get_strategic_layers(
    num_layers: int,
    fracs: tuple[float, ...] = (0.45, 0.55, 0.65, 0.75, 0.85, 0.96),
) -> list[int]:
    """Return 1-indexed relative-depth layers spanning mid conflict, arbitration, and late veto."""
    return sorted({max(1, min(num_layers, int(round(f * num_layers)))) for f in fracs})


def get_intervention_bands(num_layers: int) -> dict[str, Any]:
    """Architecture-agnostic 1-indexed layer bands for E3-B steering and LEACE."""
    gate_layer = max(1, min(num_layers - 2, int(round(0.60 * num_layers))))
    steer_start = max(gate_layer, int(round(0.68 * num_layers)))
    steer_end = min(num_layers - 1, max(steer_start + 2, int(round(0.78 * num_layers))))
    late_start = max(steer_end + 1, int(round(0.86 * num_layers)))
    late_end = num_layers
    return {
        "gate_layer": gate_layer,
        "steer_band": list(range(steer_start, steer_end + 1)),
        "late_veto_band": list(range(late_start, late_end + 1)),
        "mid_single": [steer_start],
        "late_single": [max(1, num_layers - 1)],
    }
