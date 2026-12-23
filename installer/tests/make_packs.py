"""Small model packs for run-scenarios.ps1. Each is a valid .basalt file that names its model's real architecture and image
encoder and holds no weights, so the server's config check judges the configs the installer writes for it as it would
with the real pack.

    python -I make_packs.py <release folder> <target folder> <bytes of each pack>
"""
import json
import pathlib
import sys

tree, target, size = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, str(tree / "tools"))
from model_file import ModelWriter  # noqa: E402

# file name: (architecture, further metadata, has a vision/mmproj section)
PACKS = {
    "Qwen4-35B-A3B-NVFP4.basalt": ("qwen4exp", {}, True),
    "Qwen4-35B-A3B-abliterated-NVFP4.basalt": ("qwen4exp", {}, True),
    "Muse-Glimmer-1.5-30B-NVFP4.basalt": ("museglimmer", {"museglimmer.vision.block_count": 50}, False),
    "Mistral-5-Nano-Preview-MXFP4.basalt": ("mistral5", {"mistral5.vision.block_count": 30}, False),
    "Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt": ("nemotronh", {}, False),
    "Qwen3.8-27B-QUASAR-NVFP4.basalt": ("qwen35", {}, True),
}

for name, (architecture, metadata, mmproj) in PACKS.items():
    path = target / name
    w = ModelWriter(str(path))
    w.add_bytes("meta", json.dumps({"name": path.stem, "gguf_kv": {"general.architecture": architecture, **metadata}}).encode())
    if mmproj:
        w.add_bytes("vision/mmproj", b"MMPROJ")
    w.close()
    if path.stat().st_size > size:
        sys.exit(f"{name} already has {path.stat().st_size} bytes, more than the {size} asked for")
    with open(path, "r+b") as f:
        f.truncate(size)
