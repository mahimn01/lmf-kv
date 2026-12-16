"""Vectorized RoPE key relocation and dense/compressed right-affine GatedDeltaNet page operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np

GdnStorageMode = Literal["dense", "lowrank_int8", "scalar_int8"]


def rope_shift_keys(
    keys: mx.array,
    *,
    rotary_dim: int,
    rope_theta: float,
    delta_pos: int,
) -> mx.array:
    """Apply exact orthogonal RoPE position shift ``R(p + delta_pos) = R_shift(delta_pos) R(p)``.

    Works on arbitrary leading batch/layer dimensions ``[..., seq_len, head_dim]``
    for non-traditional split-half RoPE (as used in Qwen3, Qwen3.5, Qwen3-Next, Llama),
    supporting positive, zero, and negative ``delta_pos``.
    """
    if delta_pos == 0:
        return keys

    orig_dtype = keys.dtype
    half = rotary_dim // 2
    freq_seq = mx.arange(0, half, dtype=mx.float32) / float(half)
    inv_freq = float(rope_theta) ** (-freq_seq)
    angles = float(delta_pos) * inv_freq
    cos_a = mx.cos(angles)
    sin_a = mx.sin(angles)

    expand_shape = (1,) * (keys.ndim - 1) + (half,)
    cos_a = cos_a.reshape(expand_shape)
    sin_a = sin_a.reshape(expand_shape)

    k_rot = keys[..., :rotary_dim].astype(mx.float32)
    k_pass = keys[..., rotary_dim:]
    x1 = k_rot[..., :half]
    x2 = k_rot[..., half:]
    y1 = x1 * cos_a - x2 * sin_a
    y2 = x2 * cos_a + x1 * sin_a
    rotated = mx.concatenate([y1, y2], axis=-1).astype(orig_dtype)
    if k_pass.shape[-1] > 0:
        return mx.concatenate([rotated, k_pass], axis=-1)
    return rotated


_OMEGA_CACHE: dict[tuple[int, int], mx.array] = {}


def _get_subspace_omega(d_k: int, k_sub: int) -> mx.array:
    key = (d_k, k_sub)
    om = _OMEGA_CACHE.get(key)
    if om is None:
        arr = np.random.default_rng(0).standard_normal((d_k, k_sub)).astype(np.float32)
        om = mx.array(arr)
        mx.eval(om)
        _OMEGA_CACHE[key] = om
    return om


def quantize_int8_per_row(x: mx.array) -> tuple[mx.array, mx.array]:
    """Symmetric per-row int8 quantization returning ``(q_int8, scale_fp16)``."""
    xf = x.astype(mx.float32)
    amax = mx.max(mx.abs(xf), axis=-1, keepdims=True)
    # Floor at 1e-4 (> float16 smallest normal 6.1e-5) so scale never underflows to 0.0 in fp16!
    scale = mx.maximum(amax / 127.0, 1e-4).astype(mx.float16)
    q_raw = mx.clip(mx.round(xf / scale.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
    q = mx.where(amax > 0.0, q_raw, mx.zeros_like(q_raw))
    return q, scale


def dequantize_int8_per_row(q: mx.array, scale: mx.array) -> mx.array:
    """Dequantize ``(q_int8, scale_fp16)`` back to ``float32``."""
    return q.astype(mx.float32) * scale.astype(mx.float32)


@dataclass(frozen=True)
class CompressedGdnPage:
    """Compressed residual-delta GatedDeltaNet page transport ``S_tilde + (S_in - S_prev) P``.

    Stores:
      - ``s_exit_q``, ``s_exit_scale``: symmetric per-row int8 exit state ``S_tilde_p``
        of shape ``[L_lin, 1, H_v, D_v, D_k]`` (~12.78 MB vs 50.33 MB dense ``(P, U)``).
      - ``gamma``: per-head scalar trace decay ``tr(P_h) / D_k`` in ``float16``
        of shape ``[N_heads]`` (1.5 KB), zeroed on fast-decay heads where ``||P_h||_F/sqrt(D_k) < tau``.
      - Optional rank-``r`` int8 factors ``(act_idx, L_q, L_scale, R_q, R_scale)`` for
        ``Delta P_h = P_h - gamma_h I`` on active slow-decay heads only (~1.4 MB at ``r=16``).
    """

    mode: Literal["lowrank_int8", "scalar_int8"]
    s_exit_q: mx.array
    s_exit_scale: mx.array
    gamma: mx.array  # [N_heads] float16
    act_idx: mx.array | None = None  # [K_act] int32 (sorted ascending)
    act_idx_tuple: tuple[int, ...] = ()
    l_q: mx.array | None = None  # [K_act, D_k, r] int8
    l_scale: mx.array | None = None  # [K_act, D_k, 1] float16
    r_q: mx.array | None = None  # [K_act, r, D_k] int8
    r_scale: mx.array | None = None  # [K_act, r, 1] float16

    @property
    def state_nbytes(self) -> int:
        return int(self.s_exit_q.nbytes + self.s_exit_scale.nbytes)

    @property
    def operator_nbytes(self) -> int:
        total = int(self.gamma.nbytes)
        if self.act_idx is not None:
            assert (
                self.l_q is not None
                and self.l_scale is not None
                and self.r_q is not None
                and self.r_scale is not None
            )
            total += int(
                self.act_idx.nbytes
                + self.l_q.nbytes
                + self.l_scale.nbytes
                + self.r_q.nbytes
                + self.r_scale.nbytes
            )
        return total

    @property
    def nbytes(self) -> int:
        return self.state_nbytes + self.operator_nbytes

    def dequant_s_exit(self, n_layers: int | None = None) -> mx.array:
        if n_layers is not None:
            return dequantize_int8_per_row(
                self.s_exit_q[:n_layers], self.s_exit_scale[:n_layers]
            )
        return dequantize_int8_per_row(self.s_exit_q, self.s_exit_scale)

    @classmethod
    def from_dense(
        cls,
        s_exit: mx.array,
        gdn_P: mx.array,
        *,
        mode: Literal["lowrank_int8", "scalar_int8"] = "lowrank_int8",
        rank: int = 16,
        active_threshold: float = 0.01,
    ) -> CompressedGdnPage:
        s_q, s_sc = quantize_int8_per_row(s_exit)
        l_lin, _, h_v, d_k, _ = gdn_P.shape
        n_heads = l_lin * h_v
        p_f32 = gdn_P.astype(mx.float32).reshape(n_heads, d_k, d_k)
        rms_mx = mx.sqrt(mx.sum(p_f32 * p_f32, axis=(-2, -1)) / float(d_k))
        diag_idx = mx.arange(d_k)
        gammas_mx = mx.mean(p_f32[:, diag_idx, diag_idx], axis=-1)
        mx.eval(rms_mx, gammas_mx)

        rms_np = np.array(rms_mx)
        gammas_np = np.array(gammas_mx)
        active_mask = rms_np >= active_threshold
        gammas_masked = np.where(active_mask, gammas_np, 0.0).astype(np.float16)
        gamma_mx = mx.array(gammas_masked)

        if mode == "scalar_int8" or not np.any(active_mask):
            mx.eval(s_q, s_sc, gamma_mx)
            return cls(
                mode=mode,
                s_exit_q=s_q,
                s_exit_scale=s_sc,
                gamma=gamma_mx,
            )

        act_indices = np.nonzero(active_mask)[0].astype(np.int32)
        act_mx = mx.array(act_indices)
        act_tup = tuple(int(x) for x in act_indices)
        r_eff = min(rank, d_k)
        k_sub = r_eff + 8

        p_act = p_f32[act_mx]
        g_act = mx.array(gammas_np[act_indices], dtype=mx.float32)[:, None, None]
        delta_mx = p_act - g_act * mx.eye(d_k, dtype=mx.float32)[None, :, :]

        if k_sub < d_k:
            # Pure-MLX GPU 2-step Cholesky-QR subspace iteration + tiny k_sub x k_sub eigh (~30x faster than host SVD)
            omega = _get_subspace_omega(d_k, k_sub)
            dt = delta_mx.transpose(0, 2, 1)
            y = delta_mx @ omega  # [K_act, d_k, k_sub]
            eye_k = mx.eye(k_sub, dtype=mx.float32)[None, :, :] * 1e-6
            for _ in range(2):
                gram = y.transpose(0, 2, 1) @ y + eye_k
                chol = mx.linalg.cholesky(gram, stream=mx.cpu)
                cinv = mx.linalg.tri_inv(chol, upper=False, stream=mx.cpu)
                q = y @ cinv.transpose(0, 2, 1)
                z = dt @ q
                gram_z = z.transpose(0, 2, 1) @ z + eye_k
                chol_z = mx.linalg.cholesky(gram_z, stream=mx.cpu)
                cinv_z = mx.linalg.tri_inv(chol_z, upper=False, stream=mx.cpu)
                qz = z @ cinv_z.transpose(0, 2, 1)
                y = delta_mx @ qz
            gram = y.transpose(0, 2, 1) @ y + eye_k
            chol = mx.linalg.cholesky(gram, stream=mx.cpu)
            cinv = mx.linalg.tri_inv(chol, upper=False, stream=mx.cpu)
            q = y @ cinv.transpose(0, 2, 1)  # [K_act, d_k, k_sub]
            b_small = q.transpose(0, 2, 1) @ delta_mx  # [K_act, k_sub, d_k]
            bbt = b_small @ b_small.transpose(0, 2, 1)  # [K_act, k_sub, k_sub]
            evals, evecs = mx.linalg.eigh(bbt, stream=mx.cpu)
            top_idx = mx.arange(k_sub - 1, k_sub - 1 - r_eff, -1)
            evals_r = mx.maximum(evals[:, top_idx], 1e-12)
            s_r = mx.sqrt(evals_r)  # [K_act, r_eff]
            ub_r = evecs[:, :, top_idx]  # [K_act, k_sub, r_eff]
            u_r = q @ ub_r  # [K_act, d_k, r_eff]
            vt_r = (ub_r.transpose(0, 2, 1) @ b_small) / s_r[:, :, None]
            sqrt_s = mx.sqrt(s_r)
            l_fac_mx = u_r * sqrt_s[:, None, :]
            r_fac_mx = sqrt_s[:, :, None] * vt_r
        else:
            mx.eval(delta_mx)
            delta_np = np.array(delta_mx)
            u_svd, s_svd, vt_svd = np.linalg.svd(delta_np, full_matrices=False)
            sqrt_s_np = np.sqrt(np.maximum(s_svd[:, :r_eff], 0.0))
            l_fac_mx = mx.array(u_svd[:, :, :r_eff] * sqrt_s_np[:, None, :])
            r_fac_mx = mx.array(sqrt_s_np[:, :, None] * vt_svd[:, :r_eff, :])

        l_q, l_sc = quantize_int8_per_row(l_fac_mx)
        r_q, r_sc = quantize_int8_per_row(r_fac_mx)
        mx.eval(s_q, s_sc, gamma_mx, act_mx, l_q, l_sc, r_q, r_sc)
        return cls(
            mode="lowrank_int8",
            s_exit_q=s_q,
            s_exit_scale=s_sc,
            gamma=gamma_mx,
            act_idx=act_mx,
            act_idx_tuple=act_tup,
            l_q=l_q,
            l_scale=l_sc,
            r_q=r_q,
            r_scale=r_sc,
        )

    def apply(
        self,
        state_stack: mx.array,
        s_prev_tilde: mx.array,
        *,
        use_propagator: bool = True,
        n_layers: int | None = None,
        pre_dequant_s_tilde: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Advance ``state_stack`` and return ``(new_state, dequantized_s_tilde)`` in one pass."""
        import bisect

        s_tilde = (
            pre_dequant_s_tilde[:n_layers]
            if (pre_dequant_s_tilde is not None and n_layers is not None)
            else (
                pre_dequant_s_tilde
                if pre_dequant_s_tilde is not None
                else self.dequant_s_exit(n_layers=n_layers)
            )
        )
        if not use_propagator:
            return s_tilde, s_tilde

        l_lin, _, h_v, d_v, d_k = s_tilde.shape
        n_h = l_lin * h_v
        delta_s = (
            state_stack[:l_lin].astype(mx.float32)
            - s_prev_tilde[:l_lin].astype(mx.float32)
        ).reshape(n_h, d_v, d_k)
        g_vec = self.gamma[:n_h].astype(mx.float32)[:, None, None]
        out = s_tilde.reshape(n_h, d_v, d_k) + delta_s * g_vec

        if (
            self.mode == "lowrank_int8"
            and self.act_idx is not None
            and self.l_q is not None
            and self.l_scale is not None
            and self.r_q is not None
            and self.r_scale is not None
        ):
            if n_layers is None:
                k_keep = len(self.act_idx_tuple)
            else:
                k_keep = bisect.bisect_left(self.act_idx_tuple, n_h)
            if k_keep > 0:
                act = self.act_idx[:k_keep]
                lq = self.l_q[:k_keep]
                lsc = self.l_scale[:k_keep]
                rq = self.r_q[:k_keep]
                rsc = self.r_scale[:k_keep]
                d_act = delta_s[act]  # [K_act, D_v, D_k]
                l_mat = dequantize_int8_per_row(lq, lsc)  # [K_act, D_k, r]
                r_mat = dequantize_int8_per_row(rq, rsc)  # [K_act, r, D_k]
                corr = (d_act @ l_mat) @ r_mat
                out = out.at[act].add(corr)

        return out.reshape(l_lin, 1, h_v, d_v, d_k), s_tilde


@dataclass(frozen=True)
class CompiledHybridPage:
    """Compiled page stacked across all linear and full-attention layers.

    Supports pure-Transformer models (``gdn_P is None``) as well as hybrid GDN models
    with either dense ``(gdn_P, gdn_U)`` or ``CompressedGdnPage`` storage.
    """

    tokens: tuple[int, ...]
    orig_offset: int
    keys: mx.array
    values: mx.array
    doc_tok_start: int = 0
    doc_tok_end: int = 0
    gdn_P: mx.array | None = None
    gdn_U: mx.array | None = None
    conv_tail: mx.array | None = None
    compressed_gdn: CompressedGdnPage | None = None

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def kv_nbytes(self) -> int:
        return int(self.keys.nbytes + self.values.nbytes)

    @property
    def gdn_state_nbytes(self) -> int:
        conv_b = int(self.conv_tail.nbytes) if self.conv_tail is not None else 0
        if self.compressed_gdn is not None:
            return self.compressed_gdn.state_nbytes + conv_b
        u_b = int(self.gdn_U.nbytes) if self.gdn_U is not None else 0
        return u_b + conv_b

    @property
    def gdn_operator_nbytes(self) -> int:
        if self.compressed_gdn is not None:
            return self.compressed_gdn.operator_nbytes
        return int(self.gdn_P.nbytes) if self.gdn_P is not None else 0

    @property
    def gdn_nbytes(self) -> int:
        return self.gdn_state_nbytes + self.gdn_operator_nbytes

    @property
    def nbytes(self) -> int:
        return self.kv_nbytes + self.gdn_nbytes


@dataclass(frozen=True)
class CompiledDocumentArtifact:
    """Tier-1 single-document compiled pages + position-0 terminal snapshot."""

    doc_id: str
    version: int
    capability: str
    tokens: tuple[int, ...]
    sys_len: int
    pages: tuple[CompiledHybridPage, ...]
    first_pos_keys: mx.array  # [L_attn, 1, H_kv, L_doc, D_head]
    first_pos_values: mx.array  # [L_attn, 1, H_kv, L_doc, D_head]
    first_pos_gdn_S: mx.array | None = None  # [L_lin, 1, H_v, D_v, D_k]
    first_pos_conv: mx.array | None = None  # [L_lin, 1, kernel - 1, conv_dim]
    # Optional per-passage HYPIC tail operators (compiled over tokens [seam_w : L_doc] ONLY)
    passage_seam_w: int = 0
    passage_s_after_seam: mx.array | None = None
    passage_tail_P: mx.array | None = None
    passage_tail_U: mx.array | None = None
    passage_tail_compressed: CompressedGdnPage | None = None

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def kv_nbytes(self) -> int:
        return int(self.first_pos_keys.nbytes + self.first_pos_values.nbytes)

    @property
    def gdn_state_nbytes(self) -> int:
        return sum(p.gdn_state_nbytes for p in self.pages)

    @property
    def gdn_operator_nbytes(self) -> int:
        return sum(p.gdn_operator_nbytes for p in self.pages)

    @property
    def gdn_nbytes(self) -> int:
        # Consistent per-page accounting (first_pos_gdn_S is an in-memory cache of the final page exit state)
        return self.gdn_state_nbytes + self.gdn_operator_nbytes

    @property
    def passage_hypic_dense_state_nbytes(self) -> int:
        u_b = int(self.passage_tail_U.nbytes) if self.passage_tail_U is not None else 0
        c_b = int(self.first_pos_conv.nbytes) if self.first_pos_conv is not None else 0
        return u_b + c_b

    @property
    def passage_hypic_dense_operator_nbytes(self) -> int:
        return int(self.passage_tail_P.nbytes) if self.passage_tail_P is not None else 0

    @property
    def passage_hypic_dense_nbytes(self) -> int:
        return self.passage_hypic_dense_state_nbytes + self.passage_hypic_dense_operator_nbytes

    @property
    def passage_hypic_compressed_state_nbytes(self) -> int:
        c_b = int(self.first_pos_conv.nbytes) if self.first_pos_conv is not None else 0
        if self.passage_tail_compressed is not None:
            return self.passage_tail_compressed.state_nbytes + c_b
        return c_b

    @property
    def passage_hypic_compressed_operator_nbytes(self) -> int:
        if self.passage_tail_compressed is not None:
            return self.passage_tail_compressed.operator_nbytes
        return 0

    @property
    def passage_hypic_compressed_nbytes(self) -> int:
        return self.passage_hypic_compressed_state_nbytes + self.passage_hypic_compressed_operator_nbytes

    @property
    def passage_linearkv_nbytes(self) -> int:
        c_b = int(self.first_pos_conv.nbytes) if self.first_pos_conv is not None else 0
        if self.passage_tail_compressed is not None:
            return self.passage_tail_compressed.state_nbytes + c_b
        if self.pages and self.pages[-1].compressed_gdn is not None:
            return self.pages[-1].compressed_gdn.state_nbytes + c_b
        s_b = int(self.first_pos_gdn_S.nbytes) if self.first_pos_gdn_S is not None else 0
        return s_b + c_b

    @property
    def nbytes(self) -> int:
        return self.kv_nbytes + self.gdn_nbytes


def apply_affine_gdn_step(
    state_stack: mx.array,
    gdn_P: mx.array,
    gdn_U: mx.array,
    *,
    use_propagator: bool = True,
) -> mx.array:
    """Advance stacked GatedDeltaNet states ``[L_lin, 1, H_v, D_v, D_k]`` in float32.

    Computes within-layer frozen-projection transport ``S_out = S_in @ P + U``.
    When ``use_propagator=False``, drops ``S_in @ P`` and resets to ``U``.
    """
    u_f32 = gdn_U.astype(mx.float32)
    if not use_propagator:
        return u_f32
    p_f32 = gdn_P.astype(mx.float32)
    return (state_stack.astype(mx.float32) @ p_f32) + u_f32


def advance_page_gdn(
    state_stack: mx.array,
    page: CompiledHybridPage,
    s_prev_tilde: mx.array,
    *,
    use_propagator: bool = True,
    n_layers: int | None = None,
    pre_dequant_s_tilde: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Advance ``state_stack`` across ``page`` using either compressed or dense storage.

    Returns ``(new_state_stack, this_page_s_tilde)`` so sequential pages chain ``s_prev_tilde``.
    """
    if page.compressed_gdn is not None:
        return page.compressed_gdn.apply(
            state_stack,
            s_prev_tilde,
            use_propagator=use_propagator,
            n_layers=n_layers,
            pre_dequant_s_tilde=pre_dequant_s_tilde,
        )

    assert page.gdn_P is not None and page.gdn_U is not None
    p_sub = page.gdn_P[:n_layers] if n_layers is not None else page.gdn_P
    u_sub = page.gdn_U[:n_layers] if n_layers is not None else page.gdn_U
    s_tilde = apply_affine_gdn_step(
        s_prev_tilde[:n_layers] if n_layers is not None else s_prev_tilde,
        p_sub,
        u_sub,
        use_propagator=True,
    )
    if not use_propagator:
        # Static compiled exit state (resets incoming cross-doc memory to compiled state)
        return s_tilde, s_tilde
    out = apply_affine_gdn_step(state_stack, p_sub, u_sub, use_propagator=True)
    return out, s_tilde


def compose_affine_gdn_span(
    pages: list[CompiledHybridPage],
    *,
    use_propagator: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Associatively fold dense ``(P_1, U_1), ..., (P_m, U_m)`` into ``(P_span, U_span, conv_last)``."""
    if not pages:
        raise ValueError("Cannot compose an empty page span.")
    assert (
        pages[0].gdn_P is not None
        and pages[0].gdn_U is not None
        and pages[-1].conv_tail is not None
    )
    p_acc = pages[0].gdn_P.astype(mx.float32)
    u_acc = pages[0].gdn_U.astype(mx.float32)
    for page in pages[1:]:
        assert page.gdn_P is not None and page.gdn_U is not None
        p_next = page.gdn_P.astype(mx.float32)
        u_next = page.gdn_U.astype(mx.float32)
        if use_propagator:
            p_acc = p_acc @ p_next
            u_acc = (u_acc @ p_next) + u_next
        else:
            u_acc = u_next
    return p_acc, u_acc, pages[-1].conv_tail
