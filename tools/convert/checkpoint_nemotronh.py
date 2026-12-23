"""A nemotronh pack (NVIDIA Nemotron-Labs-Cascade-3-30B-A3B / Nemotron-H hybrid Mamba-2 + MoE + NoPE GQA Attention)
straight from the official BF16 safetensors checkpoint, for tools/convert/convert.py.

  experts             routed experts per MoE layer (`E`), gateless uncapped relu2 `[up_proj | down_proj | 16B tail]`:
                        NVFP4 (type 40) rounded once from BF16 with `moe_intermediate_size` padded with zeros to a
                        multiple of 128 (1856 -> 1920), tail FP32 `{s_up, s_up, s_down, 0}`
  experts.layout      one `layer gu_type d_type offset blob_bytes` line per MoE layer (global layer index)
  gguf                every dense/Mamba/attention/router tensor:
                        - token_embd.weight BF16 as stored
                        - output.weight (lm_head.weight) F8_E4M3 per-row + F32 output.scale
                        - output_norm.weight, per-layer norm.weight, conv1d weight/bias, ssm_a (-exp(A_log)),
                          dt_bias, D, ssm_norm, router weight & e_score_correction_bias as F32
                        - Mamba in_proj split into mamba_in (F8_E4M3 [d_inner + conv_dim, E]) + mamba_dt (BF16 [n_heads, E])
                        - Mamba out_proj, attention q/k/v/o, shared expert up/down, dense MLP up/down as F8_E4M3 + F32 scale
  tokenizer/*, meta   GPT-2 ByteLevel BPE vocabulary/merges, nemotronh single-digit Tekken pre-tokenizer, chat_template.jinja

Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_gemma4 as G4
import checkpoint_qwen35 as Q
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "nemotronh"
TYPE_ID = {"F32": 0, "BF16": 30, "NVFP4": 40, "F8_E4M3": 44}
NVFP4 = 40
# What the pack records as meta.checkpoint.dir, whatever the checkpoint's folder is called: it is the folder of
# installer/cascade3-fetch.py, whose conversion's SHA-256 the installer pins.
RECORDED_DIR = ".cascade3-bf16"
PAD = 128
ROWS_PER_JOB = 4096
EXPERTS_PER_JOB = 8

# Cascade-3 Tekken / Nemotron-3 pre-tokenizer regex (matches pretok_cased{false, false, true}).
NEMOTRONH_HF_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def pad_to(n: int, m: int = PAD) -> int:
    return (n + m - 1) // m * m


class Tensor:
    def __init__(self, name, form, src, how, ne, extra=None):
        self.name, self.form, self.src, self.how, self.ne, self.extra = name, form, src, how, ne, extra or {}
        self.type_id = TYPE_ID[form]

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "BF16": 2 * n, "F8_E4M3": n}[self.form]


def _refuse_non_finite(path, off: int, n: int, dt: str, name: str, step: int = 1 << 25) -> None:
    """Raise ConvertError when the BF16 or F32 values in bytes [off, off + n) of `path` hold an infinity or a NaN (all
    exponent bits set). Reads `step` bytes at a time, so a large tensor costs no more memory than that."""
    word, mask = {"BF16": ("<u2", 0x7F80), "F32": ("<u4", 0x7F800000)}[dt]
    size = np.dtype(word).itemsize
    step -= step % size
    for o in range(0, n, step):
        u = np.fromfile(path, dtype=word, count=min(step, n - o) // size, offset=off + o)
        if ((u & mask) == mask).any():
            raise S.ConvertError(f"{name} has a non-finite value")


def _slice_row_amax(ck: C.Checkpoint, src: str, row0: int, nrows: int) -> np.ndarray:
    p, off, dt, (rows, cols), _ = ck.t[src]
    if dt == "BF16":
        mm = np.memmap(p, dtype="<u2", mode="r", offset=off + row0 * cols * 2, shape=(nrows, cols))
        out = np.empty(nrows, dtype=np.uint16)
        mask = np.uint16(0x7FFF)
        step = max(1, min(nrows, (1 << 17) // max(1, cols)))
        buf = np.empty((step, cols), dtype=np.uint16)
        for r in range(0, nrows, step):
            n = min(step, nrows - r)
            np.bitwise_and(mm[r:r + n], mask, out=buf[:n])
            buf[:n].max(axis=-1, out=out[r:r + n])
        return (out.astype(np.uint32) << np.uint32(16)).view(np.float32)
    arr = ck.values(src)[row0:row0 + nrows].astype(np.float32)
    return np.abs(arr).max(axis=-1)


def _job_f8_slice(path, off, dt, src_cols, K, row0, rows, src_rows, sc, base_row=0):
    have = max(0, min(rows, src_rows - row0))
    if dt == "BF16":
        return G4._job_f8(path, off + base_row * src_cols * 2, src_cols, K, row0, rows, src_rows, sc)
    if have == 0 or src_cols == 0:
        return bytes(rows * K)
    mm = np.memmap(path, dtype="<f4", mode="r", offset=off + (base_row + row0) * src_cols * 4, shape=(have, src_cols))
    vals = np.asarray(mm, dtype=np.float64)
    if not np.isfinite(vals).all():
        return "a non-finite value"
    codes = Q.e4m3_round(vals / np.float64(sc))
    if have == rows and src_cols == K:
        return codes.tobytes()
    out = np.zeros((rows, K), dtype=np.uint8)
    out[:have, :src_cols] = codes
    return out.tobytes()


def _job_f8rows_slice(path, off, dt, src_cols, K, row0, rows, src_rows, sc):
    if dt == "BF16":
        return G4._job_f8rows(path, off, src_cols, K, row0, rows, src_rows, sc)
    have = max(0, min(rows, src_rows - row0))
    if have == 0 or src_cols == 0:
        return bytes(rows * K)
    mm = np.memmap(path, dtype="<f4", mode="r", offset=off + row0 * src_cols * 4, shape=(have, src_cols))
    vals = np.asarray(mm, dtype=np.float64)
    if not np.isfinite(vals).all():
        return "a non-finite value"
    sc64 = np.asarray(sc, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        codes = Q.e4m3_round(vals / sc64[:, None])
    if have == rows and src_cols == K:
        return codes.tobytes()
    out = np.zeros((rows, K), dtype=np.uint8)
    out[:have, :src_cols] = codes
    return out.tobytes()


def _nvfp4_padded(path, off, dt, rows, cols, pad_rows, pad_cols):
    if dt == "BF16":
        u_raw = np.fromfile(path, "<u2", count=rows * cols, offset=off).reshape(rows, cols)
        x_raw = S._bf16_to_f32(u_raw)
    else:
        x_raw = np.fromfile(path, "<f4", count=rows * cols, offset=off).reshape(rows, cols)
        u_raw = Q.bf16_round(x_raw.astype(np.float64))
    if not np.isfinite(x_raw).all():
        raise ValueError("non-finite weight in expert")
    if pad_rows == rows and pad_cols == cols:
        u, x = u_raw, x_raw
    else:
        u = np.zeros((pad_rows, pad_cols), dtype=np.uint16)
        x = np.zeros((pad_rows, pad_cols), dtype=np.float32)
        u[:rows, :cols] = u_raw
        x[:rows, :cols] = x_raw
    amax = float(np.abs(x).max())
    gs = Q.fp4q_global(amax) if amax > 0.0 else 1.0
    codes, sc = Q.fp4q_bf16(u.reshape(-1), x, gs)
    return C.nvfp4_rows(codes, sc).tobytes(), float(gs)


def _expert_blobs(specs, h, ff_raw, ff_pad) -> bytes | str:
    out = []
    for e, up_path, up_off, up_dt, dn_path, dn_off, dn_dt in specs:
        try:
            bu, su = _nvfp4_padded(up_path, up_off, up_dt, ff_raw, h, ff_pad, h)
            bd, sd = _nvfp4_padded(dn_path, dn_off, dn_dt, h, ff_raw, h, ff_pad)
        except ValueError as exc:
            return f"expert {e}: {exc}"
        tail = np.array([su, su, sd, 0.0], dtype="<f4")
        if not (np.isfinite(tail).all() and tail[0] > 0 and tail[2] > 0):
            return f"expert {e}: non-finite or non-positive NVFP4 scale"
        out += [bu, bd, tail.tobytes()]
    return b"".join(out)


def _job(args):
    kind = args[0]
    if kind == "experts":
        return _expert_blobs(*args[1:])
    if kind == "f8rows":
        return _job_f8rows_slice(*args[1:])
    return _job_f8_slice(*args[1:])


class Plan:
    """The pack's `gguf` tensors for a Nemotron-H checkpoint."""

    def __init__(self, ck: C.Checkpoint):
        c = ck.config
        if c.get("model_type") != "nemotron_h":
            raise S.ConvertError(f"config.json: model_type {c.get('model_type')!r}, expected 'nemotron_h'")
        for k, want in (("attention_bias", False), ("mlp_bias", False), ("mamba_proj_bias", False),
                        ("use_bias", False), ("mlp_hidden_act", "relu2"), ("mamba_hidden_act", "silu"),
                        ("norm_topk_prob", True)):
            if k in c and c[k] != want:
                raise S.ConvertError(f"config.json: {k} = {c[k]!r}; expected {want!r}")
        if int(c.get("n_group", 1)) != 1 or int(c.get("topk_group", 1)) != 1:
            raise S.ConvertError("config.json: grouped MoE routing (n_group > 1) is not supported")

        self.ck = ck
        self.pattern = str(c["hybrid_override_pattern"])
        self.n_layers = int(c["num_hidden_layers"])
        if len(self.pattern) != self.n_layers:
            raise S.ConvertError(f"hybrid_override_pattern length {len(self.pattern)} != num_hidden_layers {self.n_layers}")
        self.h = int(c["hidden_size"])
        self.n_vocab = int(c["vocab_size"])
        if self.h % PAD != 0:
            raise S.ConvertError(f"hidden_size {self.h} must be a multiple of {PAD}")

        self.tied = bool(c.get("tie_word_embeddings", False))
        self.use_conv_bias = bool(c.get("use_conv_bias", True))
        self.m_heads = int(c.get("mamba_num_heads", 0))
        self.m_hdim = int(c.get("mamba_head_dim", 0))
        self.m_groups = int(c.get("n_groups", 0))
        self.m_state = int(c.get("ssm_state_size", 0))
        self.m_conv = int(c.get("conv_kernel", 4))
        self.m_inner = self.m_heads * self.m_hdim
        self.m_conv_dim = self.m_inner + 2 * self.m_groups * self.m_state
        self.m_in_cols = self.m_inner + self.m_conv_dim

        self.a_heads = int(c.get("num_attention_heads", 0))
        self.a_kv = int(c.get("num_key_value_heads", 0))
        self.a_hd = int(c.get("head_dim", self.h // max(self.a_heads, 1)))

        self.n_expert = int(c.get("n_routed_experts", 0))
        self.n_used = int(c.get("num_experts_per_tok", 0))
        self.ff_exp_raw = int(c.get("moe_intermediate_size", 0))
        self.ff_exp_pad = pad_to(self.ff_exp_raw) if self.ff_exp_raw > 0 else 0
        self.ff_shared_raw = int(c.get("moe_shared_expert_intermediate_size", 0))
        self.ff_shared_pad = pad_to(self.ff_shared_raw) if self.ff_shared_raw > 0 else 0
        self.ff_dense_raw = int(c.get("intermediate_size", 0))
        self.ff_dense_pad = pad_to(self.ff_dense_raw) if self.ff_dense_raw > 0 else 0

        self.moe_layers = [l for l, ch in enumerate(self.pattern) if ch == "E"]
        self.tensors: dict[str, Tensor] = {}

        self._raw("token_embd.weight", "backbone.embeddings.weight", [self.h, self.n_vocab], form="BF16")
        head_src = "backbone.embeddings.weight" if self.tied else "lm_head.weight"
        self._f8("output.weight", head_src, [self.h, self.n_vocab], per_row=True)
        self._raw("output_norm.weight", "backbone.norm_f.weight", [self.h], form="F32")

        used_src = {"backbone.embeddings.weight", head_src, "backbone.norm_f.weight"}
        for l, ch in enumerate(self.pattern):
            L = f"backbone.layers.{l}."
            b = f"blk.{l}."
            self._raw(b + "norm.weight", L + "norm.weight", [self.h], form="F32")
            used_src.add(L + "norm.weight")
            M = L + "mixer."
            if ch == "M":
                in_src = M + "in_proj.weight"
                shape = self._check_src(in_src, ("BF16", "F32"))
                if shape != [self.m_in_cols + self.m_heads, self.h]:
                    raise S.ConvertError(f"{in_src}: shape {shape}, expected {[self.m_in_cols + self.m_heads, self.h]}")
                self._f8_slice(b + "mamba_in.weight", in_src, [self.h, self.m_in_cols], base_row=0, src_rows=self.m_in_cols)
                self.tensors[b + "mamba_dt.weight"] = Tensor(
                    b + "mamba_dt.weight", "BF16", in_src, "bf16_slice", [self.h, self.m_heads],
                    {"base_row": self.m_in_cols, "src_rows": self.m_heads},
                )
                self._f8(b + "mamba_out.weight", M + "out_proj.weight", [self.m_inner, self.h])
                self._raw(b + "ssm_conv1d.weight", M + "conv1d.weight", [self.m_conv, self.m_conv_dim], form="F32")
                if self.use_conv_bias:
                    self._raw(b + "ssm_conv1d.bias", M + "conv1d.bias", [self.m_conv_dim], form="F32")
                    used_src.add(M + "conv1d.bias")
                self._check_src(M + "A_log", ("BF16", "F32"))
                self.tensors[b + "ssm_a"] = Tensor(b + "ssm_a", "F32", M + "A_log", "neg_exp", [self.m_heads])
                self._raw(b + "ssm_dt.bias", M + "dt_bias", [self.m_heads], form="F32")
                self._raw(b + "ssm_d", M + "D", [self.m_heads], form="F32")
                self._raw(b + "ssm_norm.weight", M + "norm.weight", [self.m_inner], form="F32")
                used_src |= {in_src, M + "out_proj.weight", M + "conv1d.weight", M + "A_log", M + "dt_bias",
                             M + "D", M + "norm.weight"}
            elif ch == "*":
                qd = self.a_heads * self.a_hd
                kd = self.a_kv * self.a_hd
                self._f8(b + "attn_q.weight", M + "q_proj.weight", [self.h, qd])
                self._f8(b + "attn_k.weight", M + "k_proj.weight", [self.h, kd])
                self._f8(b + "attn_v.weight", M + "v_proj.weight", [self.h, kd])
                self._f8(b + "attn_output.weight", M + "o_proj.weight", [qd, self.h])
                used_src |= {M + "q_proj.weight", M + "k_proj.weight", M + "v_proj.weight", M + "o_proj.weight"}
            elif ch == "E":
                self._raw(b + "ffn_gate_inp.weight", M + "gate.weight", [self.h, self.n_expert], form="F32")
                self._raw(b + "ffn_gate_inp.bias", M + "gate.e_score_correction_bias", [self.n_expert], form="F32")
                self._f8(b + "ffn_up_shexp.weight", M + "shared_experts.up_proj.weight",
                         [self.h, self.ff_shared_pad], pad_rows=self.ff_shared_raw)
                self._f8(b + "ffn_down_shexp.weight", M + "shared_experts.down_proj.weight",
                         [self.ff_shared_pad, self.h], pad_cols=self.ff_shared_raw)
                used_src |= {M + "gate.weight", M + "gate.e_score_correction_bias",
                             M + "shared_experts.up_proj.weight", M + "shared_experts.down_proj.weight"}
            elif ch == "-":
                self._f8(b + "ffn_up.weight", M + "up_proj.weight", [self.h, self.ff_dense_pad], pad_rows=self.ff_dense_raw)
                self._f8(b + "ffn_down.weight", M + "down_proj.weight", [self.ff_dense_pad, self.h], pad_cols=self.ff_dense_raw)
                used_src |= {M + "up_proj.weight", M + "down_proj.weight"}
            else:
                raise S.ConvertError(f"unknown hybrid_override_pattern symbol {ch!r} at layer {l}")

        extra = [k for k in ck.t if k not in used_src and ".mixer.experts." not in k]
        if extra:
            raise S.ConvertError("checkpoint tensors with no pack counterpart: " + ", ".join(extra[:8]))

    def _check_src(self, src, dtypes=("BF16", "F32")):
        if src not in self.ck.t:
            raise S.ConvertError(f"{self.ck.dir.name}: missing tensor {src}")
        _, _, dt, shape, _ = self.ck.t[src]
        if dt not in dtypes:
            raise S.ConvertError(f"{src} is {dt}, expected one of {dtypes}")
        return shape

    def _raw(self, name, src, ne, form="F32"):
        shape = self._check_src(src)
        if int(np.prod(shape)) != int(np.prod(ne)):
            raise S.ConvertError(f"{src} has shape {shape}, expected {int(np.prod(ne))} elements")
        self.tensors[name] = Tensor(name, form, src, "id", ne)

    def _f8(self, name, src, ne, pad_rows=None, pad_cols=None, per_row=False):
        shape = self._check_src(src, ("BF16", "F32"))
        want = [pad_rows or ne[1], pad_cols or ne[0]]
        if shape != want:
            raise S.ConvertError(f"{src} has shape {shape}, expected {want}")
        if ne[0] % PAD or ne[1] % PAD:
            if not per_row:
                raise S.ConvertError(f"{src}: padded shape {ne} must be multiples of {PAD}")
        self.tensors[name] = Tensor(name, "F8_E4M3", src, "rows" if per_row else "f8", ne,
                                    {"base_row": 0, "src_rows": shape[0], "src_cols": shape[1]})
        sname = name[:-len(".weight")] + ".scale"
        self.tensors[sname] = Tensor(sname, "F32", src, "row_scales" if per_row else "scale",
                                     [ne[1]] if per_row else [1], {"base_row": 0, "src_rows": shape[0]})

    def _f8_slice(self, name, src, ne, base_row, src_rows):
        if ne[0] % PAD or ne[1] % PAD:
            raise S.ConvertError(f"{src}: slice shape {ne} must be multiples of {PAD}")
        self.tensors[name] = Tensor(name, "F8_E4M3", src, "f8", ne,
                                    {"base_row": base_row, "src_rows": src_rows, "src_cols": ne[0]})
        sname = name[:-len(".weight")] + ".scale"
        self.tensors[sname] = Tensor(sname, "F32", src, "scale", [1], {"base_row": base_row, "src_rows": src_rows})

    # Tensors stored in the checkpoint in their pack form (BF16 -> BF16, F32 -> F32, or a row slice of one) are copied
    # from their bytes. The older path widened them to float64 and rounded back: the same bytes for every finite value
    # (test_checkpoint_nemotronh goes through all BF16 codes), but many times the size of Cascade-3's 704 MB embedding
    # in memory. False brings the older path back, to compare the two packs.
    raw_copy = True

    def part(self, name):
        """A non-F8 tensor as a part for ModelWriter.add_parts: a (path, offset, size) range of the checkpoint when the
        tensor is stored in its pack form, else the bytes of float_bytes. Non-finite values are refused either way."""
        t = self.tensors[name]
        if self.raw_copy and t.how in ("id", "bf16_slice"):
            p, off, dt, shape, n = self.ck.t[t.src]
            if dt == t.form:
                if t.how == "bf16_slice":
                    width = 2 * int(np.prod(shape[1:]))
                    off, n = off + t.extra["base_row"] * width, t.extra["src_rows"] * width
                if n != t.expected_bytes():
                    raise S.ConvertError(f"{name}: {n} bytes in the checkpoint, expected {t.expected_bytes()}")
                _refuse_non_finite(p, off, n, dt, name)
                return (str(p), off, n)
        return self.float_bytes(name)

    def float_bytes(self, name) -> bytes:
        t = self.tensors[name]
        if t.how == "neg_exp":
            x = (-np.exp(self.ck.values(t.src).astype(np.float64))).astype(np.float32)
        elif t.how == "scale":
            amax = float(_slice_row_amax(self.ck, t.src, t.extra["base_row"], t.extra["src_rows"]).max())
            x = np.array([G4._f8_scale(amax)], dtype=np.float32)
        elif t.how == "row_scales":
            rmax = _slice_row_amax(self.ck, t.src, 0, t.extra["src_rows"])
            x = Q.f8q_row_scales(rmax)
        elif t.how == "bf16_slice":
            b0, nr = t.extra["base_row"], t.extra["src_rows"]
            x = np.ascontiguousarray(self.ck.values(t.src)[b0:b0 + nr], dtype=np.float32).reshape(-1)
        else:
            x = np.ascontiguousarray(self.ck.values(t.src), dtype=np.float32).reshape(-1)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        if t.form == "F32":
            return x.astype("<f4").tobytes()
        u = Q.bf16_round(x.astype(np.float64))
        return u.astype("<u2").tobytes()

    def chunks(self, name, pool, depth: int = 32):
        t = self.tensors[name]
        p, off, dt, _, _ = self.ck.t[t.src]
        K, rows = t.ne
        src_rows = t.extra["src_rows"]
        src_cols = t.extra["src_cols"]
        base_row = t.extra.get("base_row", 0)
        if t.how == "rows":
            sc = Q.f8q_row_scales(_slice_row_amax(self.ck, t.src, 0, src_rows))
            jobs = (("f8rows", str(p), off, dt, src_cols, K, r, min(ROWS_PER_JOB, rows - r), src_rows,
                     sc[r:r + ROWS_PER_JOB]) for r in range(0, rows, ROWS_PER_JOB))
        else:
            amax = float(_slice_row_amax(self.ck, t.src, base_row, src_rows).max())
            s = G4._f8_scale(amax)
            jobs = (("f8", str(p), off, dt, src_cols, K, r, min(ROWS_PER_JOB, rows - r), src_rows, s, base_row)
                    for r in range(0, rows, ROWS_PER_JOB))
        for b in S.bounded_imap(pool, _job, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b


class Experts:
    """Routed NVFP4 gateless relu2 experts per MoE layer."""

    def __init__(self, ck: C.Checkpoint, plan: Plan):
        self.ck = ck
        self.n_expert = plan.n_expert
        self.h = plan.h
        self.ff_raw = plan.ff_exp_raw
        self.ff_pad = plan.ff_exp_pad
        self.blob_bytes = self.ff_pad * S.nvfp4_row_bytes(self.h) + self.h * S.nvfp4_row_bytes(self.ff_pad) + S.NVFP4_TAIL
        self.layers = []
        offset = 0
        for l in plan.moe_layers:
            for e in range(self.n_expert):
                p = f"backbone.layers.{l}.mixer.experts.{e}."
                for name, want in ((p + "up_proj.weight", [self.ff_raw, self.h]),
                                   (p + "down_proj.weight", [self.h, self.ff_raw])):
                    if name not in ck.t:
                        raise S.ConvertError(f"{ck.dir.name}: missing expert tensor {name}")
                    _, _, dt, shape, _ = ck.t[name]
                    if dt not in ("BF16", "F32") or shape != want:
                        raise S.ConvertError(f"{name}: got {dt} {shape}, expected BF16/F32 {want}")
            self.layers.append((l, offset))
            offset += self.blob_bytes * self.n_expert
        self.total = offset

    def layout_text(self) -> bytes:
        head = (
            f"# experts v6 (nemotronh gateless relu2): layer gu_type d_type offset blob_bytes "
            f"(n_expert {self.n_expert}, total {self.total}); "
            f"NVFP4 blob [up({self.ff_pad}x{self.h}) | down({self.h}x{self.ff_pad}) | FP32 {{s_up, s_up, s_down, 0}}]\n"
        )
        return (head + "".join(f"{l} {NVFP4} {NVFP4} {off} {self.blob_bytes}\n" for l, off in self.layers)).encode()

    def jobs(self):
        ck = self.ck
        for l, _ in self.layers:
            for e0 in range(0, self.n_expert, EXPERTS_PER_JOB):
                specs = []
                for e in range(e0, min(e0 + EXPERTS_PER_JOB, self.n_expert)):
                    p = f"backbone.layers.{l}.mixer.experts.{e}."
                    up = ck.t[p + "up_proj.weight"]
                    dn = ck.t[p + "down_proj.weight"]
                    specs.append((e, str(up[0]), up[1], up[2], str(dn[0]), dn[1], dn[2]))
                yield ("experts", specs, self.h, self.ff_raw, self.ff_pad)

    def chunks(self, pool, depth: int = 8):
        for b in S.bounded_imap(pool, _job, self.jobs(), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


def model_kv(ck: C.Checkpoint, plan: Plan, name: str | None) -> dict:
    c = ck.config
    d = ck.dir
    A = ARCH + "."
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    kv = {"general.architecture": ARCH, "general.type": "model", "general.file_type": 40, "general.quantization_version": 2}
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
    if "license_name" in card:
        kv["general.license.name"] = card["license_name"]
    for k, gk in (("top_k", "general.sampling.top_k"), ("top_p", "general.sampling.top_p"), ("temperature", "general.sampling.temp")):
        if k in gen:
            kv[gk] = int(gen[k]) if k == "top_k" else C.f32(gen[k])

    kv.update({
        A + "block_count": plan.n_layers,
        A + "context_length": int(c.get("max_position_embeddings", 1048576)),
        A + "embedding_length": plan.h,
        A + "vocab_size": plan.n_vocab,
        A + "hybrid_pattern": plan.pattern,
        A + "layer_norm_rms_epsilon": C.f32(c.get("layer_norm_epsilon", 1e-5)),
    })
    if "M" in plan.pattern:
        kv.update({
            A + "ssm.head_count": plan.m_heads,
            A + "ssm.head_dim": plan.m_hdim,
            A + "ssm.group_count": plan.m_groups,
            A + "ssm.state_size": plan.m_state,
            A + "ssm.conv_kernel": plan.m_conv,
            A + "ssm.use_conv_bias": plan.use_conv_bias,
        })
    if "*" in plan.pattern:
        kv.update({
            A + "attention.head_count": plan.a_heads,
            A + "attention.head_count_kv": plan.a_kv,
            A + "attention.key_length": plan.a_hd,
        })
    if "E" in plan.pattern:
        kv.update({
            A + "expert_count": plan.n_expert,
            A + "expert_used_count": plan.n_used,
            A + "expert_feed_forward_length": plan.ff_exp_pad,
            A + "expert_feed_forward_length_orig": plan.ff_exp_raw,
            A + "shared_expert_feed_forward_length": plan.ff_shared_pad,
            A + "routed_scaling_factor": C.f32(c.get("routed_scaling_factor", 2.5)),
        })
    if "-" in plan.pattern:
        kv[A + "feed_forward_length"] = plan.ff_dense_pad

    kv.update(C.tokenizer_kv(ck, pre_name=ARCH, split=NEMOTRONH_HF_SPLIT, n_vocab=plan.n_vocab))
    if "eos_token_id" in c and "tokenizer.ggml.eos_token_id" not in kv:
        kv["tokenizer.ggml.eos_token_id"] = int(c["eos_token_id"])
    return kv


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = C.Checkpoint(a.checkpoint, single=(pathlib.Path(a.checkpoint) / "model.safetensors").is_file())
        plan = Plan(ck)
        experts = Experts(ck, plan) if plan.moe_layers else None
        name = a.name or "Nemotron-Labs-Cascade-3-30B-A3B"
        kv = model_kv(ck, plan, name)
    except S.ConvertError as e:
        die(str(e))

    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            if experts:
                job.chunks("experts", experts.chunks(pool))
                job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts, names = [], []
            for n, info in plan.tensors.items():
                if info.form == "F8_E4M3":
                    parts.append(Stream(info.expected_bytes(), plan.chunks(n, pool)))
                else:
                    parts.append(plan.part(n))
                names.append(n)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for n, off in zip(names, offs):
                t_ = plan.tensors[n]
                tens[n] = {"type": t_.form, "type_id": t_.type_id, "shape": [int(x) for x in t_.ne],
                           "bytes": t_.expected_bytes(), "offset": off}
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                            for p in ck.files],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": kv.get("general.license.name") or kv.get("general.license", "")},
                "hf_config": ck.config,
                "checkpoint": {
                    "dir": RECORDED_DIR,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "experts": (f"NVFP4 gateless uncapped relu2 rounded once from BF16 "
                                f"(padded {plan.ff_exp_raw} -> {plan.ff_exp_pad}): "
                                "per matrix amax / (6 x 448), per 16 values LSE UE4M3 scale, E2M1 to nearest"),
                    "projections": "F8_E4M3 per-matrix (amax / 448); Mamba dt_proj BF16; lm_head per-row F8_E4M3",
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
