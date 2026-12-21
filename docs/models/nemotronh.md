# Nemotron-Labs Cascade-3 30B A3B (`nemotronh`)

NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B (text-only, OpenMDW-1.1): a 52-layer hybrid Mamba-2 + Mixture-of-Experts +
NoPE GQA attention architecture with a 1,048,576-token context window. Runs with `basalt serve PACK`.

## Pack

Convert the official BF16 safetensors release (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) straight to a `.basalt` v2 pack:

```sh
python3 tools/convert/convert.py --checkpoint DIR --out Nemotron-Labs-Cascade-3-30B-A3B.basalt
```

- **Routed experts (`experts`):** 23 MoE layers × 128 experts, gateless uncapped `relu2` (`[up_proj | down_proj | 16B tail]`),
  quantized once from BF16 to NVFP4 (type 40) with `moe_intermediate_size` zero-padded from 1,856 to 1,920 (exact multiple of 128).
- **Dense / Mamba / Attention projections (`gguf`):** FP8 E4M3 per-matrix (`mamba_in` split from `in_proj[:10240]`, `mamba_out`,
  `attn_{q,k,v,o}`, `shared_{up,down}`), lossless BF16 `mamba_dt` (`in_proj[10240:]`), per-row FP8 `lm_head`, BF16 `token_embd`
  (mapped host memory), and exact FP32 norms, `conv1d`, `ssm_a = -exp(A_log)`, `dt_bias`, `D`, and MoE routers.

## Architecture

- **Hybrid pattern (52 layers):** `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` — 23 Mamba-2 (`M`), 23 MoE (`E`),
  and 6 NoPE GQA attention (`*`, layers 5, 12, 19, 26, 33, 42); hidden size 2,688, vocab 131,072, RMSNorm `eps = 1e-5`.
- **Mamba-2:** 64 heads × 64 head dim (`d_inner = 4,096`), 8 groups, `d_state = 128`, causal depthwise `conv1d` (`kernel = 4`)
  with bias + SiLU, register-resident FP32 SSM scan (bit-exact across decode, batch windows, rollback and prefill), and gated
  group RMSNorm (`norm_before_gate = False`, `group_size = 512`).
- **MoE:** Sigmoid top-6 of 128 routed experts with `e_score_correction_bias` and `routed_scaling_factor = 2.5` (gateless
  uncapped `relu2`), plus 1 shared `relu2` expert (`intermediate_size = 3,712`).
- **Attention:** 32 query heads, 2 KV heads, `head_dim = 128`, NoPE (no rotary embeddings, no Q/K norm), scale `1 / sqrt(128)`.

## KV cache & checkpoints

Only 6 layers carry KV caches (`--kv fp16` default: 6 KiB/tok; `--kv int8` / `--kv fp8`: 3.375 KiB/tok per-head scaled).
Conversation checkpoints (`--prompt-cache`, `--prompt-cache-tail`) save the 23 Mamba-2 layers' FP32 `ssm_state` (48.2 MiB)
and `conv_state` (1.7 MiB) alongside the 6 attention layers' cells. `--prompt-cache-tail` (default 2, `0` = off) also takes
one at the last multiples of 2,048 tokens before the turn checkpoint, so another question about the same document reads only
from there.

## Chat

The `nemotronh` dialect (`serve/models/nemotronh.py`) renders the checkpoint's ChatML template with `<think>...</think>`
reasoning (`enable_thinking`, `preserve_reasoning` mapped to `truncate_history_thinking`) and Qwen3-Coder XML tool calls
(`<tool_call><function=...><parameter=...>`).
