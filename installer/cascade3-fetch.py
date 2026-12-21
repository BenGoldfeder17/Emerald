"""Downloads NVIDIA Nemotron-Labs-Cascade-3-30B-A3B BF16 safetensors at a pinned revision,
converts them locally to an NVFP4 .basalt pack using tools/convert/convert.py, and removes
the temporary BF16 shards once the pack is written. Used by installer/install.ps1.

    python -I cascade3-fetch.py <repo> <revision> <emerald-root> <out-pack>
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import snapshot_download  # noqa: E402


def main() -> int:
    repo, revision, root_s, out_s = sys.argv[1:5]
    root = pathlib.Path(root_s).resolve()
    out_pack = pathlib.Path(out_s).resolve()
    tmp_dir = out_pack.parent / ".cascade3-bf16"
    tmp_out = out_pack.with_suffix(".basalt.converting")
    convert_py = root / "tools" / "convert" / "convert.py"
    if not convert_py.is_file():
        print(f"error: {convert_py} is missing; cannot convert Cascade-3 locally", file=sys.stderr)
        return 1

    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {repo} @ {revision[:12]} into {tmp_dir} (resumable)...", flush=True)
    snapshot_download(
        repo_id=repo,
        revision=revision,
        local_dir=str(tmp_dir),
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "tokenizer*", "LICENSE*"],
    )

    if tmp_out.exists():
        tmp_out.unlink()
    workers = max(2, min(12, (os.cpu_count() or 8)))
    cmd = [
        sys.executable,
        "-I",
        str(convert_py),
        "--checkpoint",
        str(tmp_dir),
        "--out",
        str(tmp_out),
        "--name",
        "Nemotron-Labs-Cascade-3-30B-A3B",
        "--workers",
        str(workers),
    ]
    print(f"converting BF16 checkpoint -> {out_pack.name} ({workers} workers)...", flush=True)
    rc = subprocess.call(cmd)
    if rc != 0 or not tmp_out.is_file():
        print(f"error: conversion failed (exit {rc})", file=sys.stderr)
        return rc or 1

    if out_pack.exists():
        out_pack.unlink()
    tmp_out.replace(out_pack)
    print(f"converted: {out_pack} ({out_pack.stat().st_size:,} bytes)", flush=True)

    print(f"cleaning up temporary BF16 shards in {tmp_dir}...", flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
