"""The KV cache formats of each architecture, for checks that run without the engine (serve/config_check.py), and what a
saved conversation takes in them (serve/engine/read_book.py)."""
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

# What a saved conversation takes: the MiB of one state (a checkpoint, or its end), and the KiB of a token's K/V by format.
# From the engines' own lines "the outgoing conversation of N tokens went to RAM (M MiB)" in 1.3.0's runs, nvfp4's from the
# GB of a restore of 949,412 tokens. The states weigh most in a short chat: 11,059 tokens of Qwen4 are 377 MiB, 34 KiB a
# token, and 131,502 are 1,740 MiB, 13.5.
SAVED = {"qwen4exp": (63.0, {"int8": 11.6, "nvfp4": 6.9, "fp16": 21.3}),        # the 35B-A3B packs
         "museglimmer": (41.5, {"int8": 6.9}),
         "mistral5": (30.2, {"fp8": 6.4}),
         "nemotronh": (48.2, {"fp16": 5.8})}


def saved_sizes(arch: str | None, kv: str | None) -> tuple[int, int] | None:
    """The bytes of a state and of a token of a saved conversation at the K/V format `kv` (None: the architecture's
    default); None where nobody measured them."""
    state, tokens = SAVED.get(arch, (0.0, {}))
    size = tokens.get(kv or KV_FORMATS.get(arch, ("",))[0])
    return None if size is None else (int(state * (1 << 20)), int(size * 1024))
