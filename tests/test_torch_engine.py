"""CPU regression tests for src/lmf_kv/torch_engine.py (no GPU required).

Verifies real production paths:
  1. Independent float64 left-action recurrence (< 1e-11, rejecting reversed order) and direct comparison
     against production `TorchLmfKvHybridEngine._extract_gdn_affine_batched` in float32 (< 1e-5).
  2. Mixed active/subthreshold heads, exact 0.01 boundary tie, and retained fp16 gamma (2 B/head).
  3. Per-row int8 quantization: zero-row masking, exact 1e-4 scale floor, and finiteness.
  4. Low-rank int8 compression, byte reduction, and explicit rejection of unsupported `mode="dense"`.
  5. Partial RoPE rotation composition via `_rope_shift_keys_torch` (rotated dims compose, tail unchanged).
  6. `CompiledDocTorch` storage accounting (both bf16 and fp32 exit dtypes) and `_make_position_ids` geometry.
  7. End-to-end tiny synthetic `Qwen3_5ForCausalLM` hybrid engine paths:
     - Immutable prefix cache across repeated `Prefix-Only` queries;
     - `Exit-Overwrite+Seam` short-passage boundary (`len <= w` stays live vs. `len > w` overwrites);
     - `QuerySelect-GDN` unconditional first-page admission above target budget;
     - Explicit rejection of unsupported hybrid `mode="boundary"`.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    torch_chunk_gated_delta_rule,
)

from lmf_kv.acl import InMemoryAcl
from lmf_kv.torch_engine import (
    CompiledDocTorch,
    TorchLmfKvHybridEngine,
    TorchPrefixBaselineEngine,
    _make_position_ids,
    _rope_shift_keys_torch,
    compress_gdn_affine,
    dequantize_int8_per_row,
    quantize_int8_per_row,
)


class _DummyTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [(sum(ord(c) for c in tok) % 97) + 1 for tok in text.split()]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


def _tiny_hybrid_model() -> Qwen3_5ForCausalLM:
    torch.manual_seed(20261215)
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        max_position_embeddings=256,
    )
    model = Qwen3_5ForCausalLM(cfg).eval()
    return model


def test_production_gdn_affine_extraction_matches_left_action() -> None:
    """Independent float64 left-action recurrence (< 1e-11) matches production `_extract_gdn_affine_batched` (< 1e-5)."""
    torch.manual_seed(42)
    n_lin, seq_len, h_v, dk = 3, 24, 2, 16
    k = torch.randn(n_lin, seq_len, h_v, dk, dtype=torch.float32)
    v = torch.randn(n_lin, seq_len, h_v, dk, dtype=torch.float32)
    g = -0.05 * torch.rand(n_lin, seq_len, h_v, dtype=torch.float32)
    beta = 0.25 * torch.rand(n_lin, seq_len, h_v, dtype=torch.float32)
    s_in = torch.randn(n_lin, h_v, dk, dk, dtype=torch.float32)

    # 1. Independent exact float64 recurrence (with L2-normalized k matching HF `use_qk_l2norm_in_kernel=True`, eps=1e-6)
    k64 = k.double()
    k64 = k64 / (k64.norm(dim=-1, keepdim=True) + 1e-6)
    v64 = v.double()
    g64 = torch.exp(g.double())
    b64 = beta.double()
    eye64 = torch.eye(dk, dtype=torch.float64).view(1, 1, dk, dk).expand(n_lin, h_v, dk, dk).clone()

    s_seq64 = s_in.double().clone()
    p_ref64 = eye64.clone()
    u_ref64 = torch.zeros_like(eye64)
    for t in range(seq_len):
        kt = k64[:, t]  # (n_lin, h_v, dk)
        vt = v64[:, t]  # (n_lin, h_v, dk)
        gt = g64[:, t].unsqueeze(-1).unsqueeze(-1)  # (n_lin, h_v, 1, 1)
        bt = b64[:, t].unsqueeze(-1).unsqueeze(-1)  # (n_lin, h_v, 1, 1)
        kk = kt.unsqueeze(-1) * kt.unsqueeze(-2)
        kv = kt.unsqueeze(-1) * vt.unsqueeze(-2)
        a_t = gt * (eye64 - bt * kk)
        b_t = bt * kv
        s_seq64 = torch.matmul(a_t, s_seq64) + b_t
        p_ref64 = torch.matmul(a_t, p_ref64)
        u_ref64 = torch.matmul(a_t, u_ref64) + b_t

    s_left64 = torch.matmul(p_ref64, s_in.double()) + u_ref64
    s_right64 = torch.matmul(s_in.double(), p_ref64) + u_ref64
    assert (s_left64 - s_seq64).abs().max().item() < 1e-11
    assert (s_right64 - s_seq64).abs().max().item() > 1e-2

    # 2. Direct call to real production `TorchLmfKvHybridEngine._extract_gdn_affine_batched` (float32)
    model = _tiny_hybrid_model()
    tok = _DummyTokenizer()
    acl = InMemoryAcl()
    eng = TorchLmfKvHybridEngine(model, tok, acl, system_prefix="sys", page_size=8, boundary_tokens=8)
    p_prod, u_prod = eng._extract_gdn_affine_batched(k, v, g, beta)
    s_prod = torch.matmul(p_prod.double(), s_in.double()) + u_prod.double()
    assert (p_prod.double() - p_ref64).abs().max().item() < 1e-5
    assert (u_prod.double() - u_ref64).abs().max().item() < 1e-5
    assert (s_prod - s_seq64).abs().max().item() < 1e-5


def test_mixed_active_subthreshold_heads_and_boundary_tie() -> None:
    """Mixed active/subthreshold heads: `< 0.01` skips factors while retaining fp16 gamma; `>= 0.01` is active."""
    n_lin, h_v, dk = 2, 4, 32
    p_stack = torch.zeros((n_lin, h_v, dk, dk), dtype=torch.float32)
    u_stack = torch.zeros((n_lin, h_v, dk, dk), dtype=torch.float32)
    eye = torch.eye(dk, dtype=torch.float32)

    # Head (0, 0): below threshold (rms = 0.005 < 0.01) -> inactive residual, fp16 gamma = 0.005 retained
    p_stack[0, 0] = 0.005 * eye
    # Head (0, 1): exact threshold tie (rms = 0.010 >= 0.01) -> active
    p_stack[0, 1] = 0.010 * eye
    # Head (1, 2): strongly active (rms = 0.25) -> active
    p_stack[1, 2] = 0.25 * eye

    comp = compress_gdn_affine(p_stack, u_stack, mode="lowrank_int8", rank=4, active_threshold=0.01)
    assert comp.act_idx is not None and comp.act_idx.numel() == 2
    assert set(comp.act_idx.tolist()) == {1, 6}  # (0*4 + 1)=1 and (1*4 + 2)=6

    # All-inactive subthreshold check: exact 2 bytes/head gamma floor
    p_sub = 0.005 * eye.view(1, 1, dk, dk).expand(n_lin, h_v, dk, dk).clone()
    comp_sub = compress_gdn_affine(p_sub, u_stack, mode="lowrank_int8", rank=4, active_threshold=0.01)
    assert comp_sub.act_idx is not None and comp_sub.act_idx.numel() == 0
    assert comp_sub.operator_nbytes == n_lin * h_v * 2

    s_in = torch.ones((n_lin, h_v, dk, dk), dtype=torch.float32)
    s_out = comp_sub.apply(s_in)
    expected = float(torch.tensor(0.005, dtype=torch.float16).float())
    assert torch.allclose(s_out, torch.full_like(s_out, expected), atol=1e-6)


def test_row_int8_quantization_zero_rows_scale_floor_and_finiteness() -> None:
    """Per-row int8 zeroes tiny rows (<1e-12), floors small scales at 1e-4, and stays strictly finite."""
    x = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1e-13, -1e-13, 0.0, 0.0],
            [1.0, -0.5, 0.25, 0.0],
            [1e-6, -2e-6, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    q, scale = quantize_int8_per_row(x)
    assert q.dtype == torch.int8
    assert scale.dtype == torch.float16
    assert torch.isfinite(scale).all()
    assert (q[0] == 0).all() and scale[0].item() == 0.0
    assert (q[1] == 0).all() and scale[1].item() == 0.0
    # Row 3 has max 2e-6 (>1e-12): scale must be floored at fp16(1e-4)
    assert math.isclose(float(scale[3].item()), float(torch.tensor(1e-4, dtype=torch.float16).item()), rel_tol=1e-3)
    rec = dequantize_int8_per_row(q, scale)
    assert torch.isfinite(rec).all()
    assert torch.allclose(rec[2], x[2], atol=0.02)


def test_lowrank_int8_compression_and_dense_mode_guard() -> None:
    """Low-rank int8 compresses an active operator and rejects unsupported `mode='dense'`."""
    torch.manual_seed(7)
    n_lin, h_v, dk = 2, 4, 64
    a = torch.randn(n_lin, h_v, dk, 4) * 0.2
    b = torch.randn(n_lin, h_v, 4, dk) * 0.2
    eye = torch.eye(dk).view(1, 1, dk, dk).expand(n_lin, h_v, dk, dk)
    p = 0.5 * eye + torch.matmul(a, b)
    u = torch.randn(n_lin, h_v, dk, dk) * 0.1

    comp = compress_gdn_affine(p, u, mode="lowrank_int8", rank=8, active_threshold=0.01)
    assert comp.operator_nbytes < p.numel() * 2

    s_in = torch.randn(n_lin, h_v, dk, dk)
    exact = torch.matmul(p, s_in) + u
    approx = comp.apply(s_in)
    rel_err = torch.linalg.norm(approx - exact) / torch.linalg.norm(exact)
    assert rel_err.item() < 0.05

    with pytest.raises(ValueError, match="compressed modes"):
        compress_gdn_affine(p, u, mode="dense", rank=8)


def test_partial_rope_rotation_composition() -> None:
    """`_rope_shift_keys_torch` composes partial RoPE shifts exactly and leaves unrotated tail dims unchanged."""
    model = _tiny_hybrid_model()
    rot_emb = model.model.rotary_emb
    torch.manual_seed(11)
    keys = torch.randn(1, 2, 5, 16, dtype=torch.float32)  # partial_rotary_factor=0.5 -> 8 rotated, 8 pass-through

    k_step = _rope_shift_keys_torch(_rope_shift_keys_torch(keys, 7, rot_emb, True), 11, rot_emb, True)
    k_direct = _rope_shift_keys_torch(keys, 18, rot_emb, True)
    assert (k_step - k_direct).abs().max().item() < 1e-5
    # Unrotated dimensions [8:16] must be bitwise identical
    assert torch.equal(k_direct[..., 8:], keys[..., 8:])
    assert not torch.equal(k_direct[..., :8], keys[..., :8])


def test_storage_accounting_and_position_ids() -> None:
    """`CompiledDocTorch` tracks both bf16 (25.5 MiB) and fp32 (49.5 MiB) exit state dtypes and Qwen3.5 3D position IDs."""
    exit_s_bf16 = torch.zeros((24, 32, 128, 128), dtype=torch.bfloat16)
    exit_s_fp32 = torch.zeros((24, 32, 128, 128), dtype=torch.float32)
    exit_conv = torch.zeros((24, 1, 8192, 4), dtype=torch.bfloat16)
    doc_bf16 = CompiledDocTorch(
        doc_id="d0",
        version=1,
        tokens=[1, 2, 3, 4],
        pages=[],
        exit_gdn_S=exit_s_bf16,
        exit_conv=exit_conv,
    )
    doc_fp32 = CompiledDocTorch(
        doc_id="d0_fp32",
        version=1,
        tokens=[1, 2, 3, 4],
        pages=[],
        exit_gdn_S=exit_s_fp32,
        exit_conv=exit_conv,
    )
    assert doc_bf16.linearkv_state_nbytes == 24 * 32 * 128 * 128 * 2 + 24 * 8192 * 4 * 2  # 25.5 MiB
    assert doc_fp32.linearkv_state_nbytes == 24 * 32 * 128 * 128 * 4 + 24 * 8192 * 4 * 2  # 49.5 MiB
    assert doc_bf16.hypic_dense_state_nbytes == 24 * 8192 * 4 * 2  # 1.5 MiB (omits exit S)

    pos35 = _make_position_ids(10, 4, torch.device("cpu"), is_qwen35=True)
    pos3 = _make_position_ids(10, 4, torch.device("cpu"), is_qwen35=False)
    assert pos35.shape == (3, 1, 4) and pos35[0, 0].tolist() == [10, 11, 12, 13]
    assert pos3.shape == (1, 4) and pos3[0].tolist() == [10, 11, 12, 13]


def test_end_to_end_tiny_hybrid_prefix_short_seam_budget_and_boundary_guard() -> None:
    """End-to-end tiny synthetic Qwen3.5 CPU test: immutable prefix, short-passage seam, budget admission, boundary guard."""
    model = _tiny_hybrid_model()
    tok = _DummyTokenizer()
    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})
    acl.set_doc_acl("d0", {"g0"})
    acl.set_doc_acl("d_short", {"g0"})
    acl.set_doc_acl("d_long", {"g0"})

    # 1. PrefixBaselineEngine: repeated prefix queries produce identical logits and never mutate cached prefix
    pref = TorchPrefixBaselineEngine(model, tok, acl, system_prefix="sys prompt")
    pref.put_document("d0", "alpha beta gamma delta epsilon zeta")
    pref.put_document("d_long", " ".join(f"w{i}" for i in range(14)))
    pref.prewarm_prefix("d0")
    cached_before = pref._prefix_cache[("d0", 1)][0].layers[3].keys.clone()
    o1 = pref.query("u0", ["d0", "d_long"], "question one", max_tokens=1, return_logits=True)
    o2 = pref.query("u0", ["d0", "d_long"], "question one", max_tokens=1, return_logits=True)
    assert torch.equal(pref._prefix_cache[("d0", 1)][0].layers[3].keys, cached_before)
    assert o1.final_logits is not None and o2.final_logits is not None
    assert torch.allclose(o1.final_logits, o2.final_logits, atol=1e-6)

    # 2. Hybrid engine: boundary_tokens=8, page_size=8, refresh_ratio=0.15
    eng = TorchLmfKvHybridEngine(
        model,
        tok,
        acl,
        system_prefix="sys prompt",
        page_size=8,
        refresh_ratio=0.15,
        boundary_tokens=8,
        passage_tail_seam=8,
        gdn_storage="lowrank_int8",
        lowrank_r=4,
    )
    eng.put_document("d0", "alpha beta gamma delta epsilon zeta eta theta")  # 8 tokens (spliced from cache)
    eng.put_document("d_short", "one two three four five six")  # 6 tokens <= w=8 -> stays completely live!
    eng.put_document("d_long", " ".join(f"tok{i}" for i in range(16)))  # 16 tokens (two 8-tok pages) -> 8 live + 8 tail

    # Short passage (len=6 <= w=8): only d0 (8 tok) is fast-forwarded; all 6 tokens of d_short stay live!
    out_short = eng.query("u0", ["d0", "d_short"], "ask short", mode="linearkv_seam", max_tokens=1)
    assert out_short.doc_tokens_fastforwarded == 8 and out_short.doc_tokens_recomputed == 6

    # Long passage (len=16 > w=8): d0 (8) + d_long tail (8) = 16 fast-forwarded; 8 seam tokens recomputed live
    out_long = eng.query("u0", ["d0", "d_long"], "ask long", mode="linearkv_seam", max_tokens=1)
    assert out_long.doc_tokens_recomputed == 8 and out_long.doc_tokens_fastforwarded == 16

    # QuerySelect unconditional first-page admission: total doc tokens = 24, 15% target = 4 tokens,
    # yet first selected 8-token page is admitted unconditionally -> doc_tokens_recomputed >= 8 (> 4)!
    out_qs = eng.query("u0", ["d0", "d_long"], "ask query", mode="full", max_tokens=1)
    assert out_qs.doc_tokens_recomputed >= 8 and len(out_qs.selected_pages) >= 1

    # Hybrid mode="boundary" must raise ValueError cleanly rather than leaving recurrent tail stale
    with pytest.raises(ValueError, match="pure-Transformer controls only"):
        eng.query("u0", ["d0", "d_long"], "ask boundary", mode="boundary", max_tokens=1)
