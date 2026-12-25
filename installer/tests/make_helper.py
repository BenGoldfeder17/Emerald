"""What scenarios-helper.ps1 needs, small: a Cascade-3 pack, a helper model for it, and the pack with the helper in it, made by the
release's own converter. The numbers in them are random and never run.

    python -I make_helper.py <release folder> <target folder>

Writes before.basalt, after.basalt, hub/config.json and hub/model.safetensors, and catalog.ps1, which puts their sizes and
hashes into the installer's catalog.
"""
import hashlib
import json
import math
import pathlib
import random
import shutil
import struct
import subprocess
import sys

tree, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(tree / "tools"))
from model_file import ModelWriter  # noqa: E402

H, VOCAB, HEADS, FF, RANK, TARGETS = 128, 64, 128, 128, 32, [1, 3]
rng = random.Random(5)


def bf16(n: int) -> bytes:
    """n numbers of about 0.01 to 2, either sign."""
    return struct.pack(f"<{n}H", *(rng.getrandbits(1) << 15 | rng.randrange(0x3C00, 0x4000) for _ in range(n)))


def helper(folder: pathlib.Path) -> None:
    shapes = {"fc.weight": [H, len(TARGETS) * H], "hidden_norm.weight": [H], "norm.weight": [H],
              "candidate_selector.hidden_projection.weight": [RANK, H], "candidate_selector.predecessor_codebook": [VOCAB, RANK],
              "candidate_selector.successor_codebook": [VOCAB, RANK]}
    for name, shape in {"input_layernorm.weight": [H], "post_attention_layernorm.weight": [H], "self_attn.q_proj.weight": [HEADS, H],
                        "self_attn.k_proj.weight": [HEADS, H], "self_attn.v_proj.weight": [HEADS, H], "self_attn.o_proj.weight": [H, HEADS],
                        "self_attn.q_norm.weight": [HEADS], "self_attn.k_norm.weight": [HEADS], "mlp.gate_proj.weight": [FF, H],
                        "mlp.up_proj.weight": [FF, H], "mlp.down_proj.weight": [H, FF], "attention_conv.base_kernel": [2, 2, H],
                        "attention_conv.kernel_projection.weight": [H // 4, H], "mlp_conv.base_kernel": [2, 2, H],
                        "mlp_conv.kernel_projection.weight": [H // 4, H]}.items():
        shapes["layers.0." + name] = shape
    head, data = {}, b""
    for name, shape in shapes.items():
        raw = bf16(math.prod(shape))
        head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(head).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)
    (folder / "config.json").write_text(json.dumps({
        "architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": H, "vocab_size": VOCAB, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": HEADS, "intermediate_size": FF, "rms_norm_eps": 1e-5, "sliding_window": 2048, "is_causal": True,
        "layer_types": ["sliding_attention"], "rope_theta": 1e7, "dflash_config": {
            "block_size": 8, "mask_token_id": 18, "target_layer_ids": TARGETS, "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": RANK, "selector_top_k": 16}}), encoding="utf-8")


def pack(path: pathlib.Path) -> None:
    w = ModelWriter(str(path))
    w.add_bytes("gguf", rng.randbytes(5_000_000))
    w.add_bytes("meta", json.dumps({"name": "Nemotron-Labs-Cascade-3-30B-A3B", "arch": "nemotronh", "sources": [], "tensors": {}, "gguf_kv": {
        "general.architecture": "nemotronh", "nemotronh.embedding_length": H, "nemotronh.block_count": 6,
        "tokenizer.ggml.tokens": [str(i) for i in range(VOCAB)]}}).encode())
    w.close()


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


hub = target / "hub"
hub.mkdir(parents=True, exist_ok=True)
helper(hub)
before, after = target / "before.basalt", target / "after.basalt"
pack(before)
shutil.copyfile(before, after)
shutil.rmtree(target / "undo", ignore_errors=True)
subprocess.run([sys.executable, "-I", str(tree / "tools" / "convert" / "convert.py"), "--drafter", str(hub), "--into", str(after),
                "--undo-dir", str(target / "undo")], check=True)
files = ", ".join(f'@{{ Name = "{n}"; Size = [int64]{(hub / n).stat().st_size}; Hash = "{sha(hub / n)}" }}' for n in ("config.json", "model.safetensors"))
(target / "catalog.ps1").write_text(f"""foreach ($m in $script:ModelCatalog) {{
    if ($m.Key -ne "cascade3") {{ continue }}
    $m.Size = [int64]{before.stat().st_size}; $m.Hashes = @("{sha(before)}")
    $m.Helper = [ordered]@{{
        Name = "Nemotron-Labs-Cascade-3-30B-A3B-DFlash2"; By = "leventct"; License = "OpenMDW-1.1"; Gain = "makes new text faster, code and tool calls most (measured: code at 128 instead of 86 tokens a second, a tool call in 0.55 instead of 0.88 s)"
        Repo = "leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2"; Revision = "1f5c1ff56801b2048ac8dbaecb8d7981dc857400"; Files = @({files})
        Packs = @(@{{ Size = [int64]{after.stat().st_size}; Hash = "{sha(after)}" }})
    }}
}}
""", encoding="ascii")
