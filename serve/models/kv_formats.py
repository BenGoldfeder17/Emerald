"""The KV cache formats of each architecture, for checks that run without the engine (serve/config_check.py)."""
from __future__ import annotations

# the --kv values each architecture takes, its default first: the engine's own lists (`kv_formats()` of
# src/models/*/adapter.cpp), which serve/tests/test_config_check.py compares with these
KV_FORMATS = {
    "deepseek41": ("fp8", "fp16"),
    "ernie55": ("fp8", "fp16"),
    "gemma4": ("fp16", "fp8"),
    "hy4flash": ("fp16", "fp8", "f32"),
    "inkling2": ("fp16", "fp8", "int8", "nvfp4"),
    "mistral5": ("fp8", "int8"),
    "museglimmer": ("fp16", "fp8", "int8", "nvfp4"),
    "nemotronh": ("fp16", "int8", "fp8"),
    "qwen35": ("fp16", "int8", "nvfp4", "k8v5"),
    "qwen35moe": ("fp16", "int8", "nvfp4", "k8v5"),
    "qwen4exp": ("fp16", "int8", "nvfp4", "k8v4", "k8v5"),
}
