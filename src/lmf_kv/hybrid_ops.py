"""Vectorized RoPE key relocation and right-affine GatedDeltaNet page operators."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx


def rope_shift_keys(
    keys: mx.array,
    *,
    rotary_dim: int,
    rope_theta: float,
    delta_pos: int,
) -> mx.array:
    """Apply exact orthogonal RoPE position shift ``R(p + delta_pos) = R_shift(delta_pos) R(p)``.

    Works on arbitrary leading batch/layer dimensions ``[..., seq_len, head_dim]``
    for non-traditional split-half RoPE (as used in Qwen3.5 / Qwen3-Next / Llama),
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

    # Broadcast cos_a and sin_a across all leading axes [..., half]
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


@dataclass(frozen=True)
class CompiledHybridPage:
    """256-token compiled page stacked across all linear and full-attention layers.

    Shapes:
      - ``tokens``:      tuple of token IDs in this page (length ``L_p <= 256``)
      - ``orig_offset``: canonical position offset at which ``keys`` were RoPE-encoded
      - ``keys``:        ``[L_attn, 1, H_kv, L_p, D_head]`` (model dtype, e.g. bfloat16)
      - ``values``:      ``[L_attn, 1, H_kv, L_p, D_head]``
      - ``gdn_P``:       ``[L_lin, 1, H_v, D_k, D_k]`` (bfloat16 or float32 propagator)
      - ``gdn_U``:       ``[L_lin, 1, H_v, D_v, D_k]`` (bfloat16 or float32 innovation)
      - ``conv_tail``:   ``[L_lin, 1, kernel - 1, conv_dim]``
    """

    tokens: tuple[int, ...]
    orig_offset: int
    keys: mx.array
    values: mx.array
    gdn_P: mx.array
    gdn_U: mx.array
    conv_tail: mx.array

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def kv_nbytes(self) -> int:
        return int(self.keys.nbytes + self.values.nbytes)

    @property
    def gdn_nbytes(self) -> int:
        return int(self.gdn_P.nbytes + self.gdn_U.nbytes + self.conv_tail.nbytes)

    @property
    def nbytes(self) -> int:
        return self.kv_nbytes + self.gdn_nbytes


@dataclass(frozen=True)
class CompiledDocumentArtifact:
    """Tier-1 single-document compiled hybrid pages + exact position-0 terminal snapshot."""

    doc_id: str
    version: int
    capability: str
    tokens: tuple[int, ...]
    sys_len: int
    pages: tuple[CompiledHybridPage, ...]
    # Terminal state when placed immediately after the shared system prefix (delta=0):
    first_pos_keys: mx.array  # [L_attn, 1, H_kv, L_doc, D_head]
    first_pos_values: mx.array  # [L_attn, 1, H_kv, L_doc, D_head]
    first_pos_gdn_S: mx.array  # [L_lin, 1, H_v, D_v, D_k] float32
    first_pos_conv: mx.array  # [L_lin, 1, kernel - 1, conv_dim]

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def nbytes(self) -> int:
        # Pages already store the position-0 KV; count unique page storage + terminal GDN.
        return sum(p.nbytes for p in self.pages) + int(
            self.first_pos_gdn_S.nbytes + self.first_pos_conv.nbytes
        )


def apply_affine_gdn_step(
    state_stack: mx.array,
    gdn_P: mx.array,
    gdn_U: mx.array,
    *,
    use_propagator: bool = True,
) -> mx.array:
    """Advance stacked GatedDeltaNet states ``[L_lin, 1, H_v, D_v, D_k]`` in float32.

    Computes ``S_out = S_in @ P + U`` across all 24 linear layers in a single batched GEMM.
    When ``use_propagator=False`` (ablation ``LMF-KV-NoGDNProp``), drops ``S_in @ P``.
    """
    u_f32 = gdn_U.astype(mx.float32)
    if not use_propagator:
        return u_f32
    p_f32 = gdn_P.astype(mx.float32)
    return (state_stack.astype(mx.float32) @ p_f32) + u_f32


def compose_affine_gdn_span(
    pages: list[CompiledHybridPage],
    *,
    use_propagator: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Associatively fold ``(P_1, U_1), ..., (P_m, U_m)`` into ``(P_span, U_span, conv_last)``."""
    if not pages:
        raise ValueError("Cannot compose an empty page span.")
    p_acc = pages[0].gdn_P.astype(mx.float32)
    u_acc = pages[0].gdn_U.astype(mx.float32)
    for page in pages[1:]:
        p_next = page.gdn_P.astype(mx.float32)
        u_next = page.gdn_U.astype(mx.float32)
        if use_propagator:
            p_acc = p_acc @ p_next
            u_acc = (u_acc @ p_next) + u_next
        else:
            u_acc = u_next
    return p_acc, u_acc, pages[-1].conv_tail
