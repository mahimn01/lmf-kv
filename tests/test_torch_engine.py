"""CPU PyTorch unit tests for src/lmf_kv/torch_engine.py (algebra, quantization, storage accounting, RoPE).

Skipped automatically if PyTorch is absent (e.g. legacy Apple Silicon MLX venv); runs in <2s on CPU when torch is installed.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from lmf_kv.torch_engine import (  # noqa: E402
    CompiledDocTorch,
    CompressedGdnOpTorch,
    _make_position_ids,
    compress_gdn_affine,
    dequantize_int8_per_row,
    quantize_int8_per_row,
)


def _direct_gdn_step(s: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Reference token-by-token left-action GatedDeltaNet recurrence: S_t = g_t(I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T."""
    # k, v: [H, D], g, beta: [H], s: [H, D, D]
    ks = torch.einsum("hd,hdv->hv", k, s)  # k^T S_{t-1} -> [H, D_v]
    s_next = g[:, None, None] * s + beta[:, None, None] * torch.einsum("hk,hv->hkv", k, v - g[:, None] * ks)
    return s_next


def test_left_action_affine_unrolling_exact() -> None:
    """Verify Proposition 1 left-action affine identity S_L = P @ S_0 + U matches token-by-token recurrence."""
    torch.manual_seed(42)
    H, D, L = 4, 16, 25
    k = torch.nn.functional.normalize(torch.randn(L, H, D, dtype=torch.float64), dim=-1)
    v = torch.randn(L, H, D, dtype=torch.float64) * 0.5
    g = torch.full((L, H), 0.98, dtype=torch.float64)
    beta = torch.sigmoid(torch.randn(L, H, dtype=torch.float64)) * 0.5

    # Extract P = T(I)|_{v=0} and U = T(0)
    P = torch.eye(D, dtype=torch.float64).unsqueeze(0).expand(H, D, D).clone()
    U = torch.zeros(H, D, D, dtype=torch.float64)
    z_v = torch.zeros(H, D, dtype=torch.float64)
    for t in range(L):
        P = _direct_gdn_step(P, k[t], z_v, g[t], beta[t])
        U = _direct_gdn_step(U, k[t], v[t], g[t], beta[t])

    # Check arbitrary incoming state S_0
    S0 = torch.randn(H, D, D, dtype=torch.float64)
    S_seq = S0.clone()
    for t in range(L):
        S_seq = _direct_gdn_step(S_seq, k[t], v[t], g[t], beta[t])

    S_left = torch.matmul(P, S0) + U
    S_right = torch.matmul(S0, P) + U
    assert (S_seq - S_left).abs().max().item() < 1e-11
    # Confirm non-commutativity: right action disagrees substantially
    assert (S_seq - S_right).abs().max().item() > 1e-2


def test_subthreshold_head_retains_fp16_gamma_and_exact_bytes() -> None:
    """Confirm heads below active_threshold skip residual factors yet STILL retain and apply fp16 gamma (2 B/head)."""
    n_lin, h_v, d = 2, 4, 16
    P = 0.005 * torch.eye(d, dtype=torch.float32).view(1, 1, d, d).expand(n_lin, h_v, d, d).clone()
    U = torch.zeros(n_lin, h_v, d, d, dtype=torch.float32)

    comp = compress_gdn_affine(P, U, mode="lowrank_int8", rank=4, active_threshold=0.01)
    assert isinstance(comp, CompressedGdnOpTorch)
    # All 8 heads fall below 0.01 RMS -> zero active residual indices
    assert comp.act_idx is None or comp.act_idx.numel() == 0
    # Operator bytes MUST equal 2 bytes per head (fp16 gamma), NOT 0!
    assert comp.operator_nbytes == n_lin * h_v * 2
    # Applying to identity recovers ~0.005 * I (fp16 rounding), NOT zero!
    S_in = torch.eye(d, dtype=torch.float32).view(1, 1, d, d).expand(n_lin, h_v, d, d).clone()
    S_out = comp.apply(S_in)
    assert torch.allclose(S_out, 0.005 * S_in, atol=1e-4)


def test_row_int8_quantization_zero_rows_and_scale_floor() -> None:
    """Verify symmetric per-row int8 quantization handles zero rows cleanly and produces zero NaNs."""
    x = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1e-14, -1e-14, 0.0, 0.0],
            [1.27, -0.635, 0.0, 0.254],
            [-1e-5, 2e-5, -3e-5, 4e-5],
        ],
        dtype=torch.float32,
    )
    q, sc = quantize_int8_per_row(x)
    assert q.dtype == torch.int8
    assert sc.dtype == torch.float16
    assert not torch.isnan(sc).any()
    # Zero and sub-1e-12 rows map cleanly to zero codes and zero scale
    assert (q[0] == 0).all() and sc[0].item() == 0.0
    assert (q[1] == 0).all() and sc[1].item() == 0.0
    # Non-zero normal row reconstructs accurately
    deq = dequantize_int8_per_row(q, sc)
    assert not torch.isnan(deq).any()
    assert (deq[2] - x[2]).abs().max().item() < 0.02


def test_lowrank_int8_compression_reduces_bytes_and_approximates_operator() -> None:
    """Verify trace-shifted rank-r Cholesky-QR factorization reconstructs a low-rank + isotropic operator cleanly."""
    torch.manual_seed(7)
    n_lin, h_v, d, r = 2, 4, 32, 4
    gamma_true = 0.7
    L_true = torch.randn(n_lin, h_v, d, r) * 0.2
    R_true = torch.randn(n_lin, h_v, r, d) * 0.2
    P = gamma_true * torch.eye(d).view(1, 1, d, d) + torch.matmul(L_true, R_true)
    U = torch.randn(n_lin, h_v, d, d) * 0.1

    comp = compress_gdn_affine(P, U, mode="lowrank_int8", rank=r, active_threshold=0.01)
    S_in = torch.randn(n_lin, h_v, d, d)
    ref = torch.matmul(P, S_in) + U
    approx = comp.apply(S_in)
    rel_err = (approx - ref).norm() / ref.norm()
    assert rel_err.item() < 0.05

    # Active operator bytes are strictly smaller than bf16 dense P bytes
    dense_p_bytes = P.numel() * 2
    assert comp.operator_nbytes < dense_p_bytes


def test_storage_accounting_and_position_ids() -> None:
    """Verify CompiledDocTorch byte accounting reflects actual dtypes and _make_position_ids shapes."""
    n_lin, h_v, d = 2, 4, 16
    P = 0.5 * torch.eye(d, dtype=torch.float32).view(1, 1, d, d).expand(n_lin, h_v, d, d).clone()
    U = torch.randn(n_lin, h_v, d, d, dtype=torch.float32)
    comp = compress_gdn_affine(P, U, mode="lowrank_int8", rank=4, active_threshold=0.01)

    exit_conv = torch.zeros(n_lin, 64, 4, dtype=torch.bfloat16)
    exit_s_bf16 = torch.zeros(n_lin, h_v, d, d, dtype=torch.bfloat16)
    exit_s_fp32 = torch.zeros(n_lin, h_v, d, d, dtype=torch.float32)

    doc_bf16 = CompiledDocTorch(
        doc_id="d0", version=1, tokens=[1, 2, 3, 4], pages=[],
        exit_conv=exit_conv, exit_gdn_S=exit_s_bf16, tail_seam_w=2,
        tail_P=None, tail_U=None, tail_comp=comp, compile_ms=1.0,
    )
    doc_fp32 = CompiledDocTorch(
        doc_id="d1", version=1, tokens=[1, 2, 3, 4], pages=[],
        exit_conv=exit_conv, exit_gdn_S=exit_s_fp32, tail_seam_w=2,
        tail_P=None, tail_U=None, tail_comp=comp, compile_ms=1.0,
    )
    conv_b = exit_conv.numel() * 2
    assert doc_bf16.linearkv_state_nbytes == exit_s_bf16.numel() * 2 + conv_b
    assert doc_fp32.linearkv_state_nbytes == exit_s_fp32.numel() * 4 + conv_b
    assert doc_bf16.hypic_comp_state_nbytes == comp.state_nbytes + conv_b
    assert doc_bf16.hypic_comp_operator_nbytes == comp.operator_nbytes

    pos_hyb = _make_position_ids(10, 5, torch.device("cpu"), is_qwen35=True)
    pos_pure = _make_position_ids(10, 5, torch.device("cpu"), is_qwen35=False)
    assert pos_hyb.shape == (3, 1, 5) and pos_hyb[0, 0].tolist() == [10, 11, 12, 13, 14]
    assert pos_pure.shape == (1, 5) and pos_pure[0].tolist() == [10, 11, 12, 13, 14]
