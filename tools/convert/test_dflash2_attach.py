"""The DFlash 2 drafter's rounding for the section: which tensors take which type, the Q8_0 bytes and the NVFP4 planes."""
import argparse
import io
import json
import struct
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import checkpoint_experts as CE  # noqa: E402
import checkpoint_qwen35 as Q35  # noqa: E402
import dflash2_attach as D  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile, ModelWriter, undo_append  # noqa: E402


def bf16_rows(rows, cols, seed):
    w = (np.random.default_rng(seed).standard_normal((rows, cols)) * 0.02).astype(np.float32)
    return (w.view(np.uint32) >> 16).astype(np.uint16)


def planes(codes: np.ndarray, sc: np.ndarray) -> bytes:
    """NVFP4_PLANES bytes of codes [rows, K / 2] and UE4M3 scales [rows, K / 16] (nvfp4_planes.hpp's formula)."""
    rows, cols = codes.shape[0], codes.shape[1] * 2
    tiles = np.zeros(rows * cols // 16, np.uint8)
    r, q = np.meshgrid(np.arange(rows), np.arange(cols // 16), indexing="ij")
    tiles[((r // 128) * (cols // 64) + q // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + q % 4] = sc
    return codes.tobytes() + tiles.tobytes()


class Rounding(unittest.TestCase):
    def test_types(self):
        self.assertEqual(D.stored_type("layers.0.self_attn.q_proj.weight", [2048, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("layers.3.mlp.down_proj.weight", [2048, 6144]), "Q8_0")
        self.assertEqual(D.stored_type("layers.0.self_attn.k_proj.weight", [100, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("fc.weight", [2048, 10240]), "Q8_0")
        self.assertEqual(D.stored_type("layers.1.mlp_conv.kernel_projection.weight", [512, 2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.hidden_projection.weight", [256, 2048]), "BF16")
        self.assertEqual(D.stored_type("layers.0.input_layernorm.weight", [2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.predecessor_codebook", [1024, 256]), "BF16")

    def test_q8_0(self):
        raw = bf16_rows(64, 64, 2)
        blob, kind, scale = D.round_tensor("layers.0.mlp.up_proj.weight", raw, [64, 64])
        self.assertEqual((kind, scale), ("Q8_0", None))
        self.assertEqual(blob, S.q8_0(S._bf16_to_f32(raw)))


class SectionTypes(unittest.TestCase):
    def test_fitting_group_takes_planes(self):
        tensors = {"layers.2.self_attn.q_proj.weight": {"shape": [256, 128]},
                   "layers.2.self_attn.k_proj.weight": {"shape": [128, 128]},
                   "layers.2.self_attn.v_proj.weight": {"shape": [128, 128]},
                   "layers.2.mlp.gate_proj.weight": {"shape": [384, 256]},
                   "layers.2.mlp.up_proj.weight": {"shape": [384, 256]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"NVFP4_PLANES"})

    def test_group_falls_back_as_a_whole(self):
        tensors = {"layers.0.self_attn.q_proj.weight": {"shape": [128, 2048]},
                   "layers.0.self_attn.k_proj.weight": {"shape": [100, 2048]},   # rows not in 128s
                   "layers.0.self_attn.v_proj.weight": {"shape": [128, 2048]},
                   "layers.0.mlp.gate_proj.weight": {"shape": [6144, 2048]},
                   "layers.0.mlp.up_proj.weight": {"shape": [6144, 96]}}         # K in 32s, not in 64s
        types = D.section_types(tensors)
        self.assertEqual([types["layers.0.self_attn." + n + "_proj.weight"] for n in "qkv"], ["Q8_0"] * 3)
        self.assertEqual([types["layers.0.mlp." + n + "_proj.weight"] for n in ("gate", "up")], ["Q8_0"] * 2)

    def test_independent_projections(self):
        tensors = {"fc.weight": {"shape": [2048, 10240]},                        # no layer prefix
                   "layers.0.self_attn.q_proj.weight": {"shape": [2048, 2048]},
                   "layers.0.self_attn.k_proj.weight": {"shape": [512, 2048]},
                   "layers.0.self_attn.v_proj.weight": {"shape": [512, 2048]},
                   "layers.0.self_attn.o_proj.weight": {"shape": [2048, 96]},    # K not in 64s
                   "layers.0.mlp.down_proj.weight": {"shape": [2048, 6240]}}    # K not in 64s
        types = D.section_types(tensors)
        self.assertEqual(types["fc.weight"], "NVFP4_PLANES")
        self.assertEqual([types["layers.0.self_attn." + n + "_proj.weight"] for n in "qkv"], ["NVFP4_PLANES"] * 3)
        self.assertEqual(types["layers.0.self_attn.o_proj.weight"], "Q8_0")
        self.assertEqual(types["layers.0.mlp.down_proj.weight"], "Q8_0")

    def test_other_tensors_stay_bf16(self):
        tensors = {"layers.1.mlp_conv.kernel_projection.weight": {"shape": [512, 2048]},
                   "layers.1.attention_conv.kernel_projection.weight": {"shape": [512, 2048]},
                   "candidate_selector.hidden_projection.weight": {"shape": [256, 2048]},
                   "layers.0.input_layernorm.weight": {"shape": [2048]},
                   "candidate_selector.predecessor_codebook": {"shape": [1024, 256]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"BF16"})

    def test_plane_shape_and_uniform_fallback(self):
        for shape in ([0, 64], [128, 0], [-128, 64], [128, -64]):
            self.assertFalse(D.nvfp4_fits(shape))
        tensors = {"layers.1.mlp.gate_proj.weight": {"shape": [128, 64]},
                   "layers.1.mlp.up_proj.weight": {"shape": [128, 48]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"BF16"})

    def test_fallback_chain(self):
        tensors = {"fc.weight": {"shape": [256, 48]},                            # K in neither 64s nor 32s
                   "layers.0.mlp.gate_proj.weight": {"shape": [256, 32]},        # K in 32s, not in 64s
                   "layers.0.mlp.up_proj.weight": {"shape": [256, 32]}}
        types = D.section_types(tensors)
        self.assertEqual(types["fc.weight"], "BF16")
        self.assertEqual([types["layers.0.mlp." + n + "_proj.weight"] for n in ("gate", "up")], ["Q8_0"] * 2)


class Nvfp4Planes(unittest.TestCase):
    def test_plane_bytes_match_the_hpp_formula(self):
        for rows, K, seed in ((128, 64, 3), (256, 128, 4)):
            raw = bf16_rows(rows, K, seed)
            blob, kind, scale = D.round_tensor("layers.0.self_attn.q_proj.weight", raw, [rows, K], "NVFP4_PLANES")
            self.assertEqual(kind, "NVFP4_PLANES")
            self.assertEqual(len(blob), rows * K // 64 * 36)
            f32 = S._bf16_to_f32(raw).reshape(rows, K)
            codes, sc, gs = CE.nvfp4_quantize(f32)
            self.assertEqual(blob, planes(codes, sc))
            self.assertEqual(scale, float(np.float32(gs)))
            self.assertEqual(scale, float(Q35.fp4q_global(float(np.abs(f32).max()))))

    def test_round_trip(self):
        rows, K = 256, 128
        raw = bf16_rows(rows, K, 5)
        blob, _, scale = D.round_tensor("fc.weight", raw, [rows, K], "NVFP4_PLANES")
        codes = np.frombuffer(blob[:rows * K // 2], np.uint8).reshape(rows, K // 2)
        r, g = np.meshgrid(np.arange(rows), np.arange(K // 16), indexing="ij")
        tiles = np.frombuffer(blob[rows * K // 2:], np.uint8)
        sc = tiles[((r // 128) * (K // 64) + g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4]
        v = np.empty((rows, K), np.float64)
        v[:, 0::2], v[:, 1::2] = Q35.E2M1[codes & 15], Q35.E2M1[codes >> 4]
        recon = v * np.repeat(Q35.UE4M3[sc], 16, axis=1) * scale
        orig = S._bf16_to_f32(raw).reshape(rows, K).astype(np.float64)
        # each value lands within the E2M1 rounding step of its group's scale (a transposed plane or a wrong scale
        # would err by whole matrices, far past this)
        bound = 2.0 * np.repeat(Q35.UE4M3[sc], 16, axis=1) * scale
        self.assertTrue(np.all(np.abs(recon - orig) <= bound))

    def test_all_zeros_gets_the_scale_one(self):
        blob, kind, scale = D.round_tensor("fc.weight", np.zeros((128, 64), np.uint16), [128, 64], "NVFP4_PLANES")
        self.assertEqual((kind, scale), ("NVFP4_PLANES", 1.0))
        self.assertEqual(blob, bytes(128 * 64 // 64 * 36))


class SectionRecords(unittest.TestCase):
    def test_records(self):
        specs = [("fc.weight", 128, 64), ("layers.0.self_attn.q_proj.weight", 128, 128),
                 ("layers.0.self_attn.o_proj.weight", 128, 96),
                 ("layers.0.mlp_conv.kernel_projection.weight", 128, 128)]
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "drafter.bin"
            data, tensors = b"", {}
            for i, (name, rows, K) in enumerate(specs):
                raw = bf16_rows(rows, K, i + 1)
                tensors[name] = {"shape": [rows, K], "offset": len(data), "bytes": raw.nbytes}
                data += raw.tobytes()
            src.write_bytes(data)
            out = io.BytesIO()
            D.write_section(src, tensors, out)
            fc = tensors["fc.weight"]
            self.assertEqual((fc["type"], fc["bytes"]), ("NVFP4_PLANES", 128 * 64 // 64 * 36))
            self.assertIsInstance(fc["scale"], float)
            q = tensors["layers.0.self_attn.q_proj.weight"]
            self.assertEqual((q["type"], q["bytes"]), ("NVFP4_PLANES", 128 * 128 // 64 * 36))
            self.assertIsInstance(q["scale"], float)
            o = tensors["layers.0.self_attn.o_proj.weight"]
            self.assertEqual((o["type"], o["bytes"]), ("Q8_0", 128 * 96 // 32 * 34))
            self.assertNotIn("scale", o)
            conv = tensors["layers.0.mlp_conv.kernel_projection.weight"]
            self.assertEqual((conv["type"], conv["bytes"]), ("BF16", 128 * 128 * 2))
            self.assertNotIn("scale", conv)
            for t in tensors.values():
                self.assertEqual(t["offset"] % 256, 0)
            self.assertEqual(out.tell(), max(t["offset"] + t["bytes"] for t in tensors.values()))

    def test_q8_and_bf16_unchanged(self):
        raw = bf16_rows(64, 64, 2)
        blob, kind, scale = D.round_tensor("layers.0.mlp.up_proj.weight", raw, [64, 64])
        self.assertEqual((kind, scale), ("Q8_0", None))
        self.assertEqual(blob, S.q8_0(S._bf16_to_f32(raw)))
        # a shape that would fit the planes still takes stored_type's Q8_0 without a kind: the 3-arg callers are unchanged
        raw2 = bf16_rows(128, 128, 6)
        blob2, kind2, scale2 = D.round_tensor("layers.0.mlp.up_proj.weight", raw2, [128, 128])
        self.assertEqual((kind2, scale2), ("Q8_0", None))
        self.assertEqual(blob2, S.q8_0(S._bf16_to_f32(raw2)))
        norm = bf16_rows(1, 64, 7)
        self.assertEqual(D.round_tensor("layers.0.input_layernorm.weight", norm, [64]), (norm.tobytes(), "BF16", None))


class TargetLayers(unittest.TestCase):
    def record(self, targets, **kw):
        H = 64
        shapes = {n: [H, H] for n in D.wanted(1)} | {"fc.weight": [H, H * len(targets)]}
        head, at = {}, 0
        for name, (rows, K) in shapes.items():
            head[name] = {"dtype": "BF16", "shape": [rows, K], "data_offsets": [at, at + rows * K * 2]}
            at += rows * K * 2
        cfg = {"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": H, "vocab_size": 100,
               "layer_types": ["sliding_attention"], "sliding_window": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
               "head_dim": 128, "intermediate_size": H, "rope_theta": 1e4,
               "dflash_config": {"conv_kernel_size": 2, "target_layer_ids": targets, "block_size": 8, "mask_token_id": 9,
                                 "conv_group_size": 16, "selector_rank": 8, "selector_top_k": 4}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.safetensors"
            text = json.dumps(head).encode()
            path.write_bytes(len(text).to_bytes(8, "little") + text + bytes(at))
            return D.dflash2_record(path, cfg, H, 100, 48, **kw)

    def test_block_input_is_the_default(self):
        r = self.record([0, 5])
        self.assertEqual(r["target_layers"], [0, 5])
        self.assertNotIn("mean_layers", r)

    def test_mean_has_its_own_layer_key(self):
        r = self.record([45, 5], hc_mean=True)
        self.assertEqual(r["mean_layers"], [45, 5])
        self.assertNotIn("target_layers", r)


def tiny_drafter(d: Path, hidden: int, vocab: int, **config) -> Path:
    """A one-layer DFlash2DraftModel of `hidden` width: model.safetensors and config.json in `d`."""
    H, ff, rank, targets = hidden, 128, 32, [1, 3]
    shapes = {"fc.weight": [H, 2 * H], "hidden_norm.weight": [H], "norm.weight": [H],
              "candidate_selector.hidden_projection.weight": [rank, H], "candidate_selector.predecessor_codebook": [vocab, rank],
              "candidate_selector.successor_codebook": [vocab, rank]}
    b = "layers.0."
    shapes |= {b + "input_layernorm.weight": [H], b + "post_attention_layernorm.weight": [H], b + "self_attn.q_proj.weight": [128, H],
               b + "self_attn.k_proj.weight": [128, H], b + "self_attn.v_proj.weight": [128, H], b + "self_attn.o_proj.weight": [H, 128],
               b + "self_attn.q_norm.weight": [128], b + "self_attn.k_norm.weight": [128], b + "mlp.gate_proj.weight": [ff, H],
               b + "mlp.up_proj.weight": [ff, H], b + "mlp.down_proj.weight": [H, ff], b + "attention_conv.base_kernel": [2, 2, H],
               b + "attention_conv.kernel_projection.weight": [H // 4, H], b + "mlp_conv.base_kernel": [2, 2, H],
               b + "mlp_conv.kernel_projection.weight": [H // 4, H]}
    head, data = {}, b""
    for i, (name, shape) in enumerate(shapes.items()):
        raw = bf16_rows(1, int(np.prod(shape)), i).tobytes()
        head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(head).encode()
    d.mkdir()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)
    (d / "config.json").write_text(json.dumps({
        "architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": H, "vocab_size": vocab, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": 128, "intermediate_size": ff, "rms_norm_eps": 1e-5, "sliding_window": 2048, "is_causal": True,
        "layer_types": ["sliding_attention"], "rope_theta": 1e7, "dflash_config": {
            "block_size": 8, "mask_token_id": 18, "target_layer_ids": targets, "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": rank, "selector_top_k": 16}, **config}), encoding="utf-8")
    return d


class IntoNemotronh(unittest.TestCase):
    H, V = 128, 64

    def pack(self, path: Path, arch="nemotronh", hidden=128) -> Path:
        w = ModelWriter(str(path))
        w.add_bytes("gguf", bytes(range(256)) * 20)
        w.add_bytes("meta", json.dumps({"arch": arch, "gguf_kv": {
            "general.architecture": arch, f"{arch}.embedding_length": hidden, f"{arch}.block_count": 6,
            "tokenizer.ggml.tokens": [str(i) for i in range(self.V)]}, "tensors": {}}).encode())
        w.close()
        return path

    def args(self, **kw):
        return argparse.Namespace(**({"undo_dir": None, "out": None, "force": False} | kw))

    def test_a_copy_with_the_drafter(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src, d = self.pack(t / "a.basalt"), tiny_drafter(t / "drafter", self.H, self.V)
            before = src.read_bytes()
            D.add_dflash2(self.args(into=str(src), drafter=str(d), out=str(t / "b.basalt")))
            self.assertEqual(src.read_bytes(), before)
            m = ModelFile(str(t / "b.basalt"))
            self.assertEqual(sorted(m.names()), ["dflash2", "gguf", "meta"])
            self.assertEqual(m.read("gguf"), bytes(range(256)) * 20)
            rec = json.loads(m.read("meta"))["dflash2"]
            self.assertEqual((rec["causal"], rec["block"], rec["target_layers"], rec["window"], rec["mask_token_id"]), (True, 8, [1, 3], 2048, 18))
            self.assertEqual(rec["bytes"], len(m.read("dflash2")))
            fc, down = rec["tensors"]["fc.weight"], rec["tensors"]["layers.0.mlp.down_proj.weight"]
            self.assertEqual((fc["type"], fc["bytes"], fc.get("k")), ("NVFP4_PLANES", 128 * 256 // 64 * 36, None))
            self.assertEqual((down["shape"], down["k"], down["bytes"]), ([128, 128], 256, 128 * 256 // 64 * 36))   # zero columns past its own
            codes = np.frombuffer(m.read("dflash2")[down["offset"]:][:128 * 128], np.uint8).reshape(128, 128)
            self.assertTrue(codes[:, :64].any() and not (codes[:, 64:] & 0x77).any())
            with self.assertRaises(SystemExit):   # the copy exists; and a pack with a drafter takes no second one
                D.add_dflash2(self.args(into=str(src), drafter=str(d), out=str(t / "b.basalt")))
            with self.assertRaises(SystemExit):
                D.add_dflash2(self.args(into=str(t / "b.basalt"), drafter=str(d), out=str(t / "c.basalt")))
            self.assertFalse((t / "c.basalt").exists())

    def test_the_head_in_nvfp4(self):
        """The pack's FP8 head, a scale a row, comes with the drafter as NVFP4 planes of the same values."""
        rng = np.random.default_rng(3)
        codes = rng.choice([c for c in range(256) if c & 127 != 127], (256, self.H)).astype(np.uint8)
        scale = rng.uniform(0.001, 0.002, 256).astype(np.float32)
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(D, "HEAD_ROWS", 128):
            t = Path(t)
            w = ModelWriter(str(t / "a.basalt"))
            w.add_bytes("gguf", codes.tobytes() + scale.tobytes())
            w.add_bytes("meta", json.dumps({"arch": "nemotronh", "gguf_kv": {
                "general.architecture": "nemotronh", "nemotronh.embedding_length": self.H, "nemotronh.block_count": 6,
                "tokenizer.ggml.tokens": [str(i) for i in range(256)]}, "tensors": {
                "output.weight": {"type": "F8_E4M3", "shape": [self.H, 256], "offset": 0, "bytes": codes.size},
                "output.scale": {"type": "F32", "shape": [256], "offset": codes.size, "bytes": 1024}}}).encode())
            w.close()
            D.add_dflash2(self.args(into=str(t / "a.basalt"), drafter=str(tiny_drafter(t / "drafter", self.H, 256)), out=str(t / "b.basalt")))
            m = ModelFile(str(t / "b.basalt"))
            rec = json.loads(m.read("meta"))["dflash2"]
            h = rec["tensors"]["head.weight"]
            self.assertEqual((h["shape"], h["k"], h["type"], h["offset"] % 256), ([256, self.H], 256, "NVFP4_PLANES", 0))
            self.assertEqual(rec["bytes"], len(m.read("dflash2")))
            want = np.zeros((256, 256), np.float32)
            want[:, :self.H] = D.E4M3[codes] * scale[:, None]
            c, sc, gs = CE.nvfp4_quantize(want)
            self.assertEqual(m.read("dflash2")[h["offset"]:][:h["bytes"]], planes(c, sc))
            self.assertEqual(h["scale"], float(gs))

    def test_in_place(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src, d = self.pack(t / "a.basalt"), tiny_drafter(t / "drafter", self.H, self.V)
            D.add_dflash2(self.args(into=str(src), drafter=str(d), undo_dir=str(t / "undo")))
            m = ModelFile(str(src))
            self.assertIn("dflash2", m.names())
            self.assertEqual(m.read("gguf"), bytes(range(256)) * 20)

    def test_the_pack_before(self):
        """What the engine names the saved conversations by: the old size, and the old bytes where the new pack has others."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src, d = self.pack(t / "a.basalt"), tiny_drafter(t / "drafter", self.H, self.V)
            old = src.read_bytes()
            D.add_dflash2(self.args(into=str(src), drafter=str(d), undo_dir=str(t / "undo")))
            m = ModelFile(str(src))
            base = json.loads(m.read("meta"))["dflash2"]["base"]
            n, last = base["sample"], (len(old) - base["sample"]) // 15
            kept = m.read("dflash2")[base["offset"]:base["offset"] + 2 * n]
            self.assertEqual((base["bytes"], kept), (len(old), old[:n] + old[last * 15:last * 15 + n]))
            new = src.read_bytes()
            for i in range(1, 15):
                self.assertEqual(new[last * i:last * i + n], old[last * i:last * i + n])

    def test_rolled_back(self):
        """--roll-back gives the pack's own bytes again: after the drafter joined it, and after a stop while it was written."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src, d = self.pack(t / "a.basalt"), tiny_drafter(t / "drafter", self.H, self.V)
            before = src.read_bytes()
            D.add_dflash2(self.args(into=str(src), drafter=str(d), undo_dir=str(t / "undo")))
            after = src.read_bytes()
            undo_append(str(src), str(t / "undo"))
            self.assertEqual(src.read_bytes(), before)
            src.write_bytes(before + b"\7" * 5000)   # stopped before the header was replaced
            undo_append(str(src), str(t / "undo"))
            self.assertEqual(src.read_bytes(), before)
            D.add_dflash2(self.args(into=str(src), drafter=str(d), undo_dir=str(t / "undo2")))
            self.assertEqual(src.read_bytes(), after)   # and the same bytes the second time

    def test_refused(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d = tiny_drafter(t / "drafter", self.H, self.V)
            for name, src in (("arch", self.pack(t / "x.basalt", arch="mistral5")), ("width", self.pack(t / "y.basalt", hidden=256))):
                with self.subTest(name), self.assertRaises(SystemExit):
                    D.add_dflash2(self.args(into=str(src), drafter=str(d), out=str(t / "o.basalt")))
            full = tiny_drafter(t / "full", self.H, self.V, layer_types=["full_attention"])
            with self.assertRaises(SystemExit):
                D.add_dflash2(self.args(into=str(self.pack(t / "z.basalt", arch="qwen4exp")), drafter=str(full), out=str(t / "o.basalt")))
            self.assertFalse((t / "o.basalt").exists())

    def test_a_full_layer_and_the_last_target(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            full = tiny_drafter(t / "full", self.H, self.V, layer_types=["full_attention"], is_causal=False)
            cfg = json.loads((full / "config.json").read_text())
            cfg["dflash_config"]["target_layer_ids"] = [1, 5]
            (full / "config.json").write_text(json.dumps(cfg))
            D.add_dflash2(self.args(into=str(self.pack(t / "z.basalt")), drafter=str(full), out=str(t / "o.basalt")))
            rec = json.loads(ModelFile(str(t / "o.basalt")).read("meta"))["dflash2"]
            self.assertEqual((rec["target_layers"], rec["causal"], rec["window"]), ([1, 5], False, 2048))


class Rope(unittest.TestCase):
    def test_top_level(self):
        self.assertEqual(D.rope_theta({"rope_theta": 10000.0}), 10000.0)

    def test_rope_parameters(self):   # transformers 5
        self.assertEqual(D.rope_theta({"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}), 10000.0)

    def test_refused(self):
        for cfg in ({}, {"rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn"}},
                    {"rope_theta": 1e4, "partial_rotary_factor": 0.5}):
            with self.assertRaises(SystemExit):
                D.rope_theta(cfg)

class Staged(unittest.TestCase):
    def test_read_by_name_then_removed(self):
        """The section's bytes are read back by name while the context is open (which a NamedTemporaryFile open with
        delete on close refuses on Windows), and the file is gone after it."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with D.staged_file(Path(d), ".dflash2-") as f:
                f.write(b"section bytes")
                f.close()
                with open(f.name, "rb") as r:
                    self.assertEqual(r.read(), b"section bytes")
                name = f.name
            self.assertFalse(Path(name).exists())
            with self.assertRaises(RuntimeError), D.staged_file(Path(d), ".dflash2-") as f:
                name = f.name
                raise RuntimeError
            self.assertFalse(Path(name).exists())


if __name__ == "__main__":
    unittest.main()
