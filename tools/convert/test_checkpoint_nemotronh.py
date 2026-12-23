"""Unit tests for tools/convert/checkpoint_nemotronh.py: builds a synthetic BF16 Nemotron-H safetensors checkpoint
(hybrid M/E/*/- pattern with unaligned moe_intermediate_size requiring zero-padding to 128), converts it to a .basalt
pack, and checks sections, metadata, shapes, NVFP4 tails, and dequantized accuracy."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

import checkpoint_nemotronh as NH  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
from convert_job import Job, fingerprint  # noqa: E402
from model_file import ModelFile  # noqa: E402


def _bf16_bytes(arr: np.ndarray) -> bytes:
    return Q.bf16_round(arr.astype(np.float64)).astype("<u2").tobytes()


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header = {}
    chunks = []
    off = 0
    for name, (dt, arr) in tensors.items():
        raw = _bf16_bytes(arr) if dt == "BF16" else np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def make_synthetic_checkpoint(dir_path: Path, *, pattern: str = "ME*-", h: int = 256, vocab: int = 256,
                              m_heads: int = 8, m_hdim: int = 32, m_groups: int = 2, m_state: int = 32, m_conv: int = 4,
                              a_heads: int = 8, a_kv: int = 2, a_hd: int = 128,
                              n_expert: int = 4, n_used: int = 2, ff_exp: int = 120, ff_shared: int = 256, ff_dense: int = 256):
    rng = np.random.default_rng(1234)
    cfg = {
        "model_type": "nemotron_h",
        "architectures": ["NemotronHForCausalLM"],
        "hidden_size": h,
        "vocab_size": vocab,
        "num_hidden_layers": len(pattern),
        "hybrid_override_pattern": pattern,
        "layer_norm_epsilon": 1e-5,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "mamba_num_heads": m_heads,
        "mamba_head_dim": m_hdim,
        "n_groups": m_groups,
        "ssm_state_size": m_state,
        "conv_kernel": m_conv,
        "use_conv_bias": True,
        "mamba_hidden_act": "silu",
        "mamba_proj_bias": False,
        "num_attention_heads": a_heads,
        "num_key_value_heads": a_kv,
        "head_dim": a_hd,
        "attention_bias": False,
        "n_routed_experts": n_expert,
        "num_experts_per_tok": n_used,
        "moe_intermediate_size": ff_exp,
        "moe_shared_expert_intermediate_size": ff_shared,
        "intermediate_size": ff_dense,
        "mlp_hidden_act": "relu2",
        "mlp_bias": False,
        "use_bias": False,
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "bos_token_id": 1,
        "eos_token_id": 11,
        "pad_token_id": 0,
    }
    (dir_path / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Minimal ByteLevel BPE tokenizer matching Cascade-3's pre-tokenizer regex
    vocab_map = {f"tok{i}": i for i in range(vocab)}
    added = [
        {"id": 0, "content": "<unk>", "special": True},
        {"id": 1, "content": "<s>", "special": True},
        {"id": 2, "content": "</s>", "special": True},
        {"id": 10, "content": "<|im_start|>", "special": True},
        {"id": 11, "content": "<|im_end|>", "special": True},
    ]
    for a in added:
        vocab_map[a["content"]] = a["id"]
    tj = {
        "version": "1.0",
        "added_tokens": added,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": NH.NEMOTRONH_HF_SPLIT}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "model": {"type": "BPE", "vocab": vocab_map, "merges": [], "ignore_merges": True},
    }
    (dir_path / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    (dir_path / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<s>", "eos_token": "<|im_end|>", "pad_token": "<unk>", "add_bos_token": False,
    }), encoding="utf-8")
    tpl = (ROOT / "serve/tests/fixtures/nemotronh_chat_template.jinja").read_text(encoding="utf-8")
    (dir_path / "chat_template.jinja").write_text(tpl, encoding="utf-8")

    def rmat(shape, scale=0.2):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    d_inner = m_heads * m_hdim
    conv_dim = d_inner + 2 * m_groups * m_state
    qd, kd = a_heads * a_hd, a_kv * a_hd

    tensors: dict[str, tuple[str, np.ndarray]] = {
        "backbone.embeddings.weight": ("BF16", rmat((vocab, h), 0.1)),
        "backbone.norm_f.weight": ("F32", np.ones(h, np.float32) + rmat((h,), 0.05)),
        "lm_head.weight": ("BF16", rmat((vocab, h), 0.1)),
    }
    for l, ch in enumerate(pattern):
        L = f"backbone.layers.{l}."
        tensors[L + "norm.weight"] = ("F32", np.ones(h, np.float32) + rmat((h,), 0.05))
        M = L + "mixer."
        if ch == "M":
            tensors[M + "in_proj.weight"] = ("BF16", rmat((d_inner + conv_dim + m_heads, h), 0.15))
            tensors[M + "out_proj.weight"] = ("BF16", rmat((h, d_inner), 0.15))
            tensors[M + "conv1d.weight"] = ("F32", rmat((conv_dim, 1, m_conv), 0.2))
            tensors[M + "conv1d.bias"] = ("F32", rmat((conv_dim,), 0.05))
            tensors[M + "A_log"] = ("F32", rmat((m_heads,), 0.5))
            tensors[M + "dt_bias"] = ("F32", rmat((m_heads,), 0.2))
            tensors[M + "D"] = ("F32", np.ones(m_heads, np.float32) + rmat((m_heads,), 0.1))
            tensors[M + "norm.weight"] = ("F32", np.ones(d_inner, np.float32) + rmat((d_inner,), 0.05))
        elif ch == "*":
            tensors[M + "q_proj.weight"] = ("BF16", rmat((qd, h), 0.15))
            tensors[M + "k_proj.weight"] = ("BF16", rmat((kd, h), 0.15))
            tensors[M + "v_proj.weight"] = ("BF16", rmat((kd, h), 0.15))
            tensors[M + "o_proj.weight"] = ("BF16", rmat((h, qd), 0.15))
        elif ch == "E":
            tensors[M + "gate.weight"] = ("F32", rmat((n_expert, h), 0.15))
            tensors[M + "gate.e_score_correction_bias"] = ("F32", rmat((n_expert,), 0.05))
            tensors[M + "shared_experts.up_proj.weight"] = ("BF16", rmat((ff_shared, h), 0.15))
            tensors[M + "shared_experts.down_proj.weight"] = ("BF16", rmat((h, ff_shared), 0.15))
            for e in range(n_expert):
                tensors[M + f"experts.{e}.up_proj.weight"] = ("BF16", rmat((ff_exp, h), 0.15))
                tensors[M + f"experts.{e}.down_proj.weight"] = ("BF16", rmat((h, ff_exp), 0.15))
        elif ch == "-":
            tensors[M + "up_proj.weight"] = ("BF16", rmat((ff_dense, h), 0.15))
            tensors[M + "down_proj.weight"] = ("BF16", rmat((h, ff_dense), 0.15))

    _write_safetensors(dir_path / "model.safetensors", tensors)
    return cfg, tensors


class NemotronHConvertTest(unittest.TestCase):
    def test_round_trip_pack_and_nvfp4_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck_dir = Path(tmp) / "ck"
            ck_dir.mkdir()
            out_pack = Path(tmp) / "out.basalt"
            cfg, raw = make_synthetic_checkpoint(ck_dir, pattern="ME*-", ff_exp=120)

            args = SimpleNamespace(
                checkpoint=str(ck_dir), out=str(out_pack), name="Cascade3-Tiny", workers=1, force=True,
            )
            NH.build(args, Job, fingerprint, lambda msg: self.fail(msg))
            self.assertTrue(out_pack.is_file())

            mf = ModelFile(str(out_pack))
            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["arch"], "nemotronh")
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "nemotronh")
            self.assertEqual(kv["nemotronh.hybrid_pattern"], "ME*-")
            self.assertEqual(kv["nemotronh.expert_feed_forward_length"], 128)      # padded 120 -> 128
            self.assertEqual(kv["nemotronh.expert_feed_forward_length_orig"], 120)
            self.assertEqual(kv["tokenizer.ggml.pre"], "nemotronh")
            self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 11)

            # Check in_proj split: mamba_in (FP8) + mamba_dt (BF16)
            tens = meta["tensors"]
            self.assertEqual(tens["blk.0.mamba_in.weight"]["type"], "F8_E4M3")
            self.assertEqual(tens["blk.0.mamba_in.weight"]["shape"], [256, 256 + 384])
            self.assertEqual(tens["blk.0.mamba_dt.weight"]["type"], "BF16")
            self.assertEqual(tens["blk.0.mamba_dt.weight"]["shape"], [256, 8])

            # Check ssm_a == -exp(A_log)
            gguf_off, _ = mf.section("gguf")
            a_info = tens["blk.0.ssm_a"]
            with open(out_pack, "rb") as f:
                f.seek(gguf_off + a_info["offset"])
                a_got = np.frombuffer(f.read(a_info["bytes"]), dtype="<f4")
            a_want = (-np.exp(raw["backbone.layers.0.mixer.A_log"][1].astype(np.float64))).astype(np.float32)
            np.testing.assert_allclose(a_got, a_want, rtol=1e-6, atol=1e-6)

            # Check experts.layout and NVFP4 tail {s_up, s_up, s_down, 0}
            layout_lines = [ln for ln in mf.read("experts.layout").decode().splitlines() if ln and not ln.startswith("#")]
            self.assertEqual(len(layout_lines), 1)
            layer_idx, gu_t, d_t, off, blob_b = map(int, layout_lines[0].split())
            self.assertEqual((layer_idx, gu_t, d_t, off), (1, 40, 40, 0))
            ex_off, ex_sz = mf.section("experts")
            self.assertEqual(ex_sz, 4 * blob_b)
            with open(out_pack, "rb") as f:
                f.seek(ex_off + blob_b - 16)
                tail = np.frombuffer(f.read(16), dtype="<f4")
            self.assertGreater(tail[0], 0.0)
            self.assertEqual(tail[0], tail[1])
            self.assertGreater(tail[2], 0.0)
            self.assertEqual(tail[3], 0.0)

    def test_every_finite_bf16_code_survives_the_float64_round_trip(self):
        """float_bytes widens BF16 to float64 and rounds back; part() copies the bytes. They agree for every code that is
        a number: both zeros, all subnormals and the largest values. Codes with all exponent bits set are refused."""
        u = np.arange(65536, dtype=np.uint32).astype("<u2")
        finite = (u & 0x7F80) != 0x7F80
        x = NH.S._bf16_to_f32(u[finite])
        np.testing.assert_array_equal(Q.bf16_round(x.astype(np.float64)), u[finite])
        self.assertEqual(int((~finite).sum()), 256)              # 2 infinities and 254 NaN codes
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "codes"
            f.write_bytes(u[finite].tobytes())
            NH._refuse_non_finite(f, 0, f.stat().st_size, "BF16", "codes", step=1000)
            for code in u[~finite]:
                f.write_bytes(np.array([0x3F80, 0x8000, 1, code], dtype="<u2").tobytes())
                with self.assertRaises(NH.S.ConvertError):
                    NH._refuse_non_finite(f, 0, 8, "BF16", "codes", step=4)
                self.assertFalse(np.isfinite(NH.S._bf16_to_f32(np.array([code], "<u2"))).any())
            for bits in (0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001):
                f.write_bytes(np.array([1, bits], dtype="<u4").tobytes())
                with self.assertRaises(NH.S.ConvertError):
                    NH._refuse_non_finite(f, 0, 8, "F32", "codes")

    def _pack(self, ck_dir: Path, out: Path, raw_copy: bool) -> bytes:
        def die(msg):
            raise NH.S.ConvertError(msg)
        old, NH.Plan.raw_copy = NH.Plan.raw_copy, raw_copy
        try:
            NH.build(SimpleNamespace(checkpoint=str(ck_dir), out=str(out), name="Cascade3-Tiny", workers=1, force=True),
                     Job, fingerprint, die)
        finally:
            NH.Plan.raw_copy = old
        return out.read_bytes()

    def test_raw_copy_writes_the_same_pack(self):
        """Copied BF16 and F32 tensors: the same pack, byte for byte, as through float_bytes, with an embedding that
        holds every finite BF16 code. The embedding is handed over as a range of the file and is never read whole."""
        with tempfile.TemporaryDirectory() as tmp:
            ck_dir = Path(tmp) / "ck"
            ck_dir.mkdir()
            make_synthetic_checkpoint(ck_dir, pattern="ME*-M", ff_exp=120)
            st = ck_dir / "model.safetensors"
            emb = NH.C.Checkpoint(ck_dir, single=True).t["backbone.embeddings.weight"]
            u = np.arange(65536, dtype=np.uint32).astype("<u2")
            u[(u & 0x7F80) == 0x7F80] = 0x8000
            self.assertEqual(emb[4], u.nbytes)
            with open(st, "r+b") as f:
                f.seek(emb[1])
                f.write(u.tobytes())
            new = self._pack(ck_dir, Path(tmp) / "new.basalt", True)
            old = self._pack(ck_dir, Path(tmp) / "old.basalt", False)
            self.assertEqual(new, old)
            self.assertEqual(new, self._pack(ck_dir, Path(tmp) / "again.basalt", True))        # reproducible
            self.assertIn(u.tobytes(), new)
            plan = NH.Plan(NH.C.Checkpoint(ck_dir, single=True))
            copied = [n for n, t in plan.tensors.items() if t.form != "F8_E4M3" and isinstance(plan.part(n), tuple)]
            for n in ("token_embd.weight", "output_norm.weight", "blk.0.mamba_dt.weight", "blk.0.ssm_conv1d.weight",
                      "blk.1.ffn_gate_inp.weight"):
                self.assertIn(n, copied)
            for n in ("blk.0.ssm_a", "output.scale", "blk.0.mamba_in.scale"):        # worked out, not copied
                self.assertNotIn(n, copied)

    def test_the_folder_s_name_does_not_change_the_pack(self):
        """The installer pins the SHA-256 of the pack it makes from its folder .cascade3-bf16; the same checkpoint in a
        folder of any other name has to give the same bytes."""
        with tempfile.TemporaryDirectory() as tmp:
            packs = {}
            for name in (".cascade3-bf16", "Nemotron-Labs-Cascade-3-30B-A3B"):
                ck_dir = Path(tmp) / name
                ck_dir.mkdir()
                make_synthetic_checkpoint(ck_dir, pattern="ME*-", ff_exp=120)
                out = Path(tmp) / f"{len(packs)}.basalt"
                packs[name] = self._pack(ck_dir, out, True)
                self.assertEqual(json.loads(ModelFile(str(out)).read("meta"))["checkpoint"]["dir"], ".cascade3-bf16")
            self.assertEqual(*packs.values())

    def test_non_finite_values_are_refused(self):
        for src, dt, bits in (("backbone.embeddings.weight", "<u2", 0x7FC0), ("backbone.embeddings.weight", "<u2", 0xFF80),
                              ("backbone.layers.0.mixer.in_proj.weight", "<u2", 0x7F81),
                              ("backbone.norm_f.weight", "<u4", 0x7FC00000)):
            for raw_copy in (True, False):
                with self.subTest(src=src, bits=hex(bits), raw_copy=raw_copy), tempfile.TemporaryDirectory() as tmp:
                    ck_dir = Path(tmp) / "ck"
                    ck_dir.mkdir()
                    make_synthetic_checkpoint(ck_dir, pattern="ME*-", ff_exp=120)
                    _, off, _, _, n = NH.C.Checkpoint(ck_dir, single=True).t[src]
                    with open(ck_dir / "model.safetensors", "r+b") as f:      # its last value: in in_proj, a mamba_dt row
                        b = np.array([bits], dtype=dt).tobytes()
                        f.seek(off + n - len(b))
                        f.write(b)
                    with self.assertRaisesRegex(NH.S.ConvertError, "non-finite"):
                        self._pack(ck_dir, Path(tmp) / "out.basalt", raw_copy)
                    self.assertEqual(list(Path(tmp).glob("*.basalt")) + list(Path(tmp).glob(".*partial")), [])


if __name__ == "__main__":
    unittest.main()
