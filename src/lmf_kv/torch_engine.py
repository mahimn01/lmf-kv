"""PyTorch/CUDA bfloat16 modular KV + compressed affine GatedDeltaNet engine for Qwen3.5 & Qwen3.

Implements LMF-KV on NVIDIA GPUs (e.g. Modal H100/H200 in unquantized bf16) using standard
HuggingFace `transformers>=5.27` `Qwen3_5` and `Qwen3` models, supporting:
  - Single-call Full-Prefill & Prefix-Only (d0) baseline (`TorchPrefixBaselineEngine`)
  - Exact within-layer affine GDN page & passage-tail operators via `torch_chunk_gated_delta_rule`
  - Int8 per-row state/factor quantization with 1e-4 scale floor & zero-row mask
  - Separated GDN state vs. operator logical byte accounting
  - Local HYPIC-Dense, HYPIC-LowRank16, and Exit-Overwrite (w=0, w=32) controls
  - EntryProbe (page, GDN/NoGDN), QuerySelect-GDN, QuerySelect-NoGDN, and pure Wide-Seam controls
  - Cache-substitution diagnostics (`causal_reset_gdn`, `causal_block_attn`) & `fixed_selected_pages`
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    apply_rotary_pos_emb,
    causal_conv1d_fn,
    torch_chunk_gated_delta_rule,
)

from .acl import AclProvider, Clock, LeaseAuthorizer

LinkMode = Literal[
    "full",
    "zero",
    "boundary",
    "no_gdn_prop",
    "cacheblend",
    "cacheblend_no_gdn",
    "cacheblend_token",
    "hypic_dense",
    "hypic_lowrank",
    "linearkv_zero",
    "linearkv_seam",
    "causal_reset_gdn",
    "causal_block_attn",
]

GdnStorageMode = Literal["dense", "lowrank_int8", "scalar_int8"]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def quantize_int8_per_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8 quantization with fp16 scale floored at 1e-4 and explicit zero-row handling."""
    xf = x.float()
    max_abs = xf.abs().amax(dim=-1, keepdim=True)
    is_zero = max_abs < 1e-12
    safe_scale = torch.clamp(max_abs / 127.0, min=1e-4)
    q = torch.where(is_zero, torch.zeros_like(xf), torch.clamp(torch.round(xf / safe_scale), -127.0, 127.0))
    scale_out = torch.where(is_zero, torch.zeros_like(safe_scale), safe_scale).to(torch.float16)
    return q.to(torch.int8), scale_out


def dequantize_int8_per_row(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.float()


@dataclass(frozen=True)
class CompressedGdnOpTorch:
    """Compressed single-state + trace-shifted low-rank int8 GDN affine operator (PyTorch layout: [L_lin, H_v, D_k, D_v])."""

    mode: GdnStorageMode
    rank: int
    n_lin: int
    h_v: int
    d_k: int
    d_v: int
    u_q: torch.Tensor  # [L_lin, H_v, D_k, D_v] int8 (zero-input exit state U)
    u_scale: torch.Tensor  # [L_lin, H_v, D_k, 1] float16
    gamma: torch.Tensor  # [L_lin, H_v] float16 (trace(P)/D_k)
    act_idx: torch.Tensor | None = None  # [K_act] int64 flat indices into L_lin * H_v
    l_q: torch.Tensor | None = None  # [K_act, D_k, r] int8
    l_scale: torch.Tensor | None = None  # [K_act, D_k, 1] float16
    r_q: torch.Tensor | None = None  # [K_act, r, D_k] int8
    r_scale: torch.Tensor | None = None  # [K_act, r, 1] float16

    @property
    def state_nbytes(self) -> int:
        return int(self.u_q.numel() * self.u_q.element_size() + self.u_scale.numel() * self.u_scale.element_size())

    @property
    def operator_nbytes(self) -> int:
        tot = int(self.gamma.numel() * self.gamma.element_size())
        if self.act_idx is not None and self.l_q is not None and self.r_q is not None:
            for t in (self.act_idx, self.l_q, self.l_scale, self.r_q, self.r_scale):
                assert t is not None
                tot += int(t.numel() * t.element_size())
        return tot

    @property
    def nbytes(self) -> int:
        return self.state_nbytes + self.operator_nbytes

    def dequant_u(self) -> torch.Tensor:
        return dequantize_int8_per_row(self.u_q, self.u_scale)

    def apply(self, s_in: torch.Tensor) -> torch.Tensor:
        """Apply S_out = P @ S_in + U in PyTorch layout [L_lin, H_v, D_k, D_v]."""
        s_f = s_in.float()
        u_f = self.dequant_u()
        out = self.gamma.float()[..., None, None] * s_f + u_f
        if self.mode == "lowrank_int8" and self.act_idx is not None and self.act_idx.numel() > 0:
            assert self.l_q is not None and self.l_scale is not None
            assert self.r_q is not None and self.r_scale is not None
            l_mat = dequantize_int8_per_row(self.l_q, self.l_scale)  # [K_act, D_k, r]
            r_mat = dequantize_int8_per_row(self.r_q, self.r_scale)  # [K_act, r, D_k]
            flat_s = s_f.reshape(self.n_lin * self.h_v, self.d_k, self.d_v)
            sel_s = flat_s[self.act_idx]  # [K_act, D_k, D_v]
            corr = torch.bmm(l_mat, torch.bmm(r_mat, sel_s))  # [K_act, D_k, D_v]
            flat_out = out.reshape(self.n_lin * self.h_v, self.d_k, self.d_v)
            flat_out[self.act_idx] = flat_out[self.act_idx] + corr
            out = flat_out.reshape(self.n_lin, self.h_v, self.d_k, self.d_v)
        return out


def _cholesky_qr(y: torch.Tensor) -> torch.Tensor:
    """Fast GPU orthonormalization of batched tall matrices y: [K, M, k] via Cholesky-QR with QR fallback."""
    gram = torch.bmm(y.transpose(-2, -1), y)  # [K, k, k]
    k = gram.shape[-1]
    tr_scale = torch.clamp(gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True), min=1e-12)
    eye_k = torch.eye(k, device=y.device, dtype=y.dtype)[None]
    gram_reg = gram + (1e-6 * tr_scale)[..., None] * eye_k
    chol, info = torch.linalg.cholesky_ex(gram_reg)
    if bool((info == 0).all().item()):
        return torch.linalg.solve_triangular(chol, y.transpose(-2, -1), upper=False).transpose(-2, -1)
    q, _ = torch.linalg.qr(y, mode="reduced")
    return q


def compress_gdn_affine(
    p_stack: torch.Tensor,
    u_stack: torch.Tensor,
    mode: GdnStorageMode = "lowrank_int8",
    rank: int = 16,
    active_threshold: float = 0.01,
) -> CompressedGdnOpTorch:
    """Compress dense GDN affine pair (P: [L_lin, H_v, D_k, D_k], U: [L_lin, H_v, D_k, D_v]).

    Uses seeded 2-step randomized subspace iteration with regularized Cholesky-QR orthonormalization
    (QR fallback) and an (r+8)x(r+8) Gram eigendecomposition.
    """
    if mode not in ("lowrank_int8", "scalar_int8"):
        raise ValueError(
            f"compress_gdn_affine only supports compressed modes ('lowrank_int8', 'scalar_int8'), got {mode!r}; "
            "dense operators are stored directly without calling compress_gdn_affine."
        )
    n_lin, h_v, d_k, d_v = u_stack.shape
    u_q, u_scale = quantize_int8_per_row(u_stack)
    pf = p_stack.float()
    diag_sum = pf.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [L_lin, H_v]
    gamma = (diag_sum / float(d_k)).to(torch.float16)

    if mode == "scalar_int8":
        return CompressedGdnOpTorch(
            mode="scalar_int8", rank=0, n_lin=n_lin, h_v=h_v, d_k=d_k, d_v=d_v,
            u_q=u_q, u_scale=u_scale, gamma=gamma,
        )

    rms = torch.linalg.norm(pf, dim=(-2, -1)) / math.sqrt(float(d_k))  # [L_lin, H_v]
    flat_rms = rms.reshape(-1)
    act_idx = torch.nonzero(flat_rms >= active_threshold, as_tuple=False).squeeze(-1)
    if act_idx.numel() == 0:
        return CompressedGdnOpTorch(
            mode="lowrank_int8", rank=rank, n_lin=n_lin, h_v=h_v, d_k=d_k, d_v=d_v,
            u_q=u_q, u_scale=u_scale, gamma=gamma, act_idx=act_idx,
        )

    flat_p = pf.reshape(n_lin * h_v, d_k, d_k)[act_idx]  # [K_act, D_k, D_k]
    flat_g = gamma.float().reshape(-1)[act_idx]  # [K_act]
    eye = torch.eye(d_k, device=pf.device, dtype=torch.float32)[None]
    delta = flat_p - flat_g[:, None, None] * eye

    k_act = int(delta.shape[0])
    r_eff = min(rank, d_k)
    k_ov = min(d_k, r_eff + 8)
    gen = torch.Generator(device="cpu").manual_seed(20261215)
    omega = torch.randn((1, d_k, k_ov), generator=gen, dtype=torch.float32).to(pf.device).expand(k_act, -1, -1)
    q = _cholesky_qr(torch.bmm(delta, omega))
    delta_t = delta.transpose(-2, -1)
    for _ in range(2):
        q_z = _cholesky_qr(torch.bmm(delta_t, q))
        q = _cholesky_qr(torch.bmm(delta, q_z))
    b_mat = torch.bmm(q.transpose(-2, -1), delta)  # [K_act, k_ov, D_k]
    g_mat = torch.bmm(b_mat, b_mat.transpose(-2, -1))  # [K_act, k_ov, k_ov] symmetric PSD
    evals, evecs = torch.linalg.eigh(g_mat)
    top_evals = torch.clamp(evals[:, -r_eff:].flip(-1), min=0.0)  # [K_act, r_eff]
    top_evecs = evecs[:, :, -r_eff:].flip(-1)  # [K_act, k_ov, r_eff]
    s_vals = torch.sqrt(top_evals)
    u_top = torch.bmm(q, top_evecs)  # [K_act, D_k, r_eff]
    vt_num = torch.bmm(top_evecs.transpose(-2, -1), b_mat)  # [K_act, r_eff, D_k]
    vh_top = torch.where(
        s_vals[:, :, None] > 1e-8,
        vt_num / torch.clamp(s_vals[:, :, None], min=1e-8),
        torch.zeros_like(vt_num),
    )
    sqrt_s = torch.sqrt(s_vals)
    l_mat = u_top * sqrt_s[:, None, :]  # [K_act, D_k, r_eff]
    r_mat = sqrt_s[:, :, None] * vh_top  # [K_act, r_eff, D_k]
    l_q, l_scale = quantize_int8_per_row(l_mat)
    r_q, r_scale = quantize_int8_per_row(r_mat)
    return CompressedGdnOpTorch(
        mode="lowrank_int8", rank=r_eff, n_lin=n_lin, h_v=h_v, d_k=d_k, d_v=d_v,
        u_q=u_q, u_scale=u_scale, gamma=gamma,
        act_idx=act_idx, l_q=l_q, l_scale=l_scale, r_q=r_q, r_scale=r_scale,
    )


@dataclass
class CompiledPageTorch:
    page_idx: int
    tokens: list[int]
    keys: torch.Tensor  # [L_full, 1, n_kv, P, head_dim] bf16
    values: torch.Tensor  # [L_full, 1, n_kv, P, head_dim] bf16
    key_centroid: torch.Tensor  # [L_full, n_kv, head_dim] float32 (unshifted unit-normed avg key)
    conv_tail: torch.Tensor | None = None  # [L_lin, 1, conv_dim, K_conv] bf16
    gdn_P: torch.Tensor | None = None  # [L_lin, H_v, D_k, D_k] bf16/fp32 (dense mode)
    gdn_U: torch.Tensor | None = None  # [L_lin, H_v, D_k, D_v] bf16/fp32 (dense mode)
    gdn_comp: CompressedGdnOpTorch | None = None
    first_tok_v_last: torch.Tensor | None = None  # [n_kv, head_dim] for CacheBlend scoring

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def kv_nbytes(self) -> int:
        return int(self.keys.numel() * self.keys.element_size() + self.values.numel() * self.values.element_size())

    @property
    def gdn_state_nbytes(self) -> int:
        c_b = int(self.conv_tail.numel() * self.conv_tail.element_size()) if self.conv_tail is not None else 0
        if self.gdn_comp is not None:
            return self.gdn_comp.state_nbytes + c_b
        u_b = int(self.gdn_U.numel() * self.gdn_U.element_size()) if self.gdn_U is not None else 0
        return u_b + c_b

    @property
    def gdn_operator_nbytes(self) -> int:
        if self.gdn_comp is not None:
            return self.gdn_comp.operator_nbytes
        return int(self.gdn_P.numel() * self.gdn_P.element_size()) if self.gdn_P is not None else 0


@dataclass
class CompiledDocTorch:
    doc_id: str
    version: int
    tokens: list[int]
    pages: list[CompiledPageTorch]
    # Full-passage exit conv & GDN state (LinearKV) and tail operator after w seam (HYPIC)
    exit_conv: torch.Tensor | None = None  # [L_lin, 1, conv_dim, K_conv]
    exit_gdn_S: torch.Tensor | None = None  # [L_lin, H_v, D_k, D_v]
    tail_seam_w: int = 0
    tail_P: torch.Tensor | None = None  # [L_lin, H_v, D_k, D_k] (dense)
    tail_U: torch.Tensor | None = None  # [L_lin, H_v, D_k, D_v] (dense)
    tail_comp: CompressedGdnOpTorch | None = None
    compile_ms: float = 0.0

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def kv_nbytes(self) -> int:
        return sum(p.kv_nbytes for p in self.pages)

    @property
    def gdn_state_nbytes(self) -> int:
        return sum(p.gdn_state_nbytes for p in self.pages)

    @property
    def gdn_operator_nbytes(self) -> int:
        return sum(p.gdn_operator_nbytes for p in self.pages)

    @property
    def hypic_dense_state_nbytes(self) -> int:
        c_b = int(self.exit_conv.numel() * self.exit_conv.element_size()) if self.exit_conv is not None else 0
        u_b = int(self.tail_U.numel() * self.tail_U.element_size()) if self.tail_U is not None else 0
        return u_b + c_b

    @property
    def hypic_dense_operator_nbytes(self) -> int:
        return int(self.tail_P.numel() * self.tail_P.element_size()) if self.tail_P is not None else 0

    @property
    def hypic_comp_state_nbytes(self) -> int:
        c_b = int(self.exit_conv.numel() * self.exit_conv.element_size()) if self.exit_conv is not None else 0
        return (self.tail_comp.state_nbytes if self.tail_comp is not None else 0) + c_b

    @property
    def hypic_comp_operator_nbytes(self) -> int:
        return self.tail_comp.operator_nbytes if self.tail_comp is not None else 0

    @property
    def linearkv_state_nbytes(self) -> int:
        c_b = int(self.exit_conv.numel() * self.exit_conv.element_size()) if self.exit_conv is not None else 0
        s_b = int(self.exit_gdn_S.numel() * self.exit_gdn_S.element_size()) if self.exit_gdn_S is not None else 0
        return s_b + c_b


@dataclass
class QueryOutcomeTorch:
    answer_text: str
    output_token_ids: list[int]
    ttft_ms: float
    total_ms: float
    doc_tokens_total: int
    doc_tokens_recomputed: int
    doc_tokens_fastforwarded: int
    source: str
    selected_pages: list[tuple[str, int, float]]
    final_logits: torch.Tensor | None = None


def unwrap_text_model(model: Any) -> tuple[Any, Any, Any]:
    """Return (text_model, lm_head, text_config) for both Qwen3.5 (multimodal/causal) and Qwen3."""
    lm_head = model.lm_head
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        tm = model.model.language_model
        cfg = model.config.text_config if hasattr(model.config, "text_config") else tm.config
        return tm, lm_head, cfg
    tm = model.model
    cfg = tm.config
    return tm, lm_head, cfg


def _make_position_ids(start_pos: int, seq_len: int, device: torch.device, is_qwen35: bool) -> torch.Tensor:
    pos = torch.arange(start_pos, start_pos + seq_len, device=device, dtype=torch.long)
    if is_qwen35:
        return pos.view(1, 1, -1).expand(3, 1, -1)
    return pos.view(1, -1)


def _rope_shift_keys_torch(
    keys: torch.Tensor,
    delta: int,
    rotary_emb: Any,
    is_qwen35: bool,
) -> torch.Tensor:
    """Exact RoPE shift of cached keys [B, n_kv, S, head_dim] by integer delta using the model's own rotary_emb."""
    if delta == 0:
        return keys
    pos = _make_position_ids(delta, 1, keys.device, is_qwen35)
    cos, sin = rotary_emb(keys, pos)  # [1, 1, rot_dim]
    cos_u = cos.unsqueeze(1)  # [1, 1, 1, rot_dim]
    sin_u = sin.unsqueeze(1)
    rot_dim = cos.shape[-1]
    k_rot = keys[..., :rot_dim]
    k_pass = keys[..., rot_dim:]
    half = rot_dim // 2
    k1, k2 = k_rot[..., :half], k_rot[..., half:]
    k_rot_half = torch.cat((-k2, k1), dim=-1)
    k_shifted = (k_rot * cos_u) + (k_rot_half * sin_u)
    if rot_dim < keys.shape[-1]:
        return torch.cat([k_shifted, k_pass], dim=-1)
    return k_shifted


def _get_kv_from_cache(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    layer = cache.layers[layer_idx]
    return layer.keys, layer.values


def _set_kv_in_cache(cache: DynamicCache, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
    layer = cache.layers[layer_idx]
    layer.keys = k
    layer.values = v
    layer.is_initialized = True


def _get_lin_from_cache(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    layer = cache.layers[layer_idx]
    return layer.conv_states[0], layer.recurrent_states[0]


def _set_lin_in_cache(
    cache: DynamicCache,
    layer_idx: int,
    conv_state: torch.Tensor | None,
    rec_state: torch.Tensor | None,
    cum_len: int,
    conv_kernel_size: int = 4,
) -> None:
    layer = cache.layers[layer_idx]
    if conv_state is not None:
        layer.conv_states[0] = conv_state.clone()
        layer.conv_kernel_size[0] = conv_kernel_size
        layer.is_conv_states_initialized[0] = True
        layer.has_previous_state[0] = True
        layer.dtype = conv_state.dtype
        layer.device = conv_state.device
    if rec_state is not None:
        layer.recurrent_states[0] = rec_state.clone()
        layer.is_recurrent_states_initialized[0] = True
    layer.cumulative_length_linear = torch.tensor(cum_len, dtype=torch.long, device=conv_state.device if conv_state is not None else rec_state.device)


def clone_dynamic_cache(cache: DynamicCache, text_config: Any) -> DynamicCache:
    """Shallow-safe tensor clone of a DynamicCache (handles both full-attention and linear-attention layers)."""
    out = DynamicCache(config=text_config)
    for i, src in enumerate(cache.layers):
        dst = out.layers[i]
        if hasattr(src, "keys") and getattr(src, "is_initialized", False) and src.keys is not None:
            dst.keys = src.keys.clone()
            dst.values = src.values.clone()
            dst.is_initialized = True
        elif hasattr(src, "conv_states"):
            for s_idx in range(src.number_of_states):
                if src.is_conv_states_initialized[s_idx] and src.conv_states[s_idx] is not None:
                    dst.conv_states[s_idx] = src.conv_states[s_idx].clone()
                    dst.conv_kernel_size[s_idx] = src.conv_kernel_size[s_idx]
                    dst.is_conv_states_initialized[s_idx] = True
                    dst.has_previous_state[s_idx] = src.has_previous_state[s_idx]
                    dst.dtype = src.dtype
                    dst.device = src.device
                if src.is_recurrent_states_initialized[s_idx] and src.recurrent_states[s_idx] is not None:
                    dst.recurrent_states[s_idx] = src.recurrent_states[s_idx].clone()
                    dst.is_recurrent_states_initialized[s_idx] = True
            dst.cumulative_length_linear = src.cumulative_length_linear.clone()
    return out


class TorchPrefixBaselineEngine:
    """Full-Prefill and Prefix-Only (d0) baseline in PyTorch bf16 with pre-tokenized documents."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        acl: AclProvider,
        *,
        system_prefix: str = "",
        clock: Clock | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.text_model, self.lm_head, self.text_config = unwrap_text_model(model)
        self.device = next(self.text_model.parameters()).device
        self.dtype = next(self.text_model.parameters()).dtype
        self.is_qwen35 = hasattr(self.text_config, "layer_types") and ("linear_attention" in self.text_config.layer_types)
        self.acl = acl
        self.auth = LeaseAuthorizer(acl, clock=clock)
        self.system_prefix = system_prefix
        self.sys_tokens: list[int] = tokenizer.encode(system_prefix) if system_prefix else []
        self._docs: dict[str, tuple[int, str, list[int]]] = {}
        self._prefix_cache: dict[tuple[str, int], tuple[DynamicCache, int]] = {}

    def put_document(self, doc_id: str, text: str) -> int:
        prev_v = self._docs[doc_id][0] if doc_id in self._docs else 0
        v = prev_v + 1
        toks = self.tokenizer.encode(text, add_special_tokens=False)
        self._docs[doc_id] = (v, text, toks)
        return v

    def prewarm_prefix(self, doc_id: str) -> None:
        v, _, toks = self._docs[doc_id]
        key = (doc_id, v)
        if key in self._prefix_cache:
            return
        with torch.no_grad():
            ids = torch.tensor([self.sys_tokens + toks], device=self.device, dtype=torch.long)
            out = self.text_model(input_ids=ids, use_cache=True)
            self._prefix_cache[key] = (out.past_key_values if hasattr(out, "past_key_values") and out.past_key_values is not None else out.cache, len(self.sys_tokens) + len(toks))

    def _greedy_decode(self, last_logits: torch.Tensor, cache: DynamicCache, max_tokens: int) -> tuple[list[int], str]:
        eos_ids = set()
        if self.tokenizer.eos_token_id is not None:
            if isinstance(self.tokenizer.eos_token_id, (list, tuple)):
                eos_ids.update(self.tokenizer.eos_token_id)
            else:
                eos_ids.add(int(self.tokenizer.eos_token_id))
        gen_ids: list[int] = []
        nxt = int(torch.argmax(last_logits[0]).item())
        for _ in range(max_tokens):
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            if len(gen_ids) >= max_tokens:
                break
            inp = torch.tensor([[nxt]], device=self.device, dtype=torch.long)
            out = self.text_model(input_ids=inp, cache=cache, use_cache=True)
            logits = self.lm_head(out.last_hidden_state[:, -1, :])
            nxt = int(torch.argmax(logits[0]).item())
        return gen_ids, self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def _authorize_docs(self, principal: str, doc_ids: list[str]) -> tuple[str, ...]:
        docs = [
            (d, self._docs[d][0], hashlib.sha256(self._docs[d][1].encode("utf-8")).hexdigest()) if d in self._docs else None
            for d in doc_ids
        ]
        return self.auth.authorize_and_mint(principal, docs, doc_ids)

    @torch.no_grad()
    def query(
        self,
        principal: str,
        doc_ids: list[str],
        query_suffix: str,
        *,
        use_prefix_d0: bool = False,
        max_tokens: int = 24,
        return_logits: bool = False,
    ) -> QueryOutcomeTorch:
        self._authorize_docs(principal, doc_ids)
        q_toks = self.tokenizer.encode(query_suffix, add_special_tokens=False)
        doc_tok_lists = [self._docs[d][2] for d in doc_ids]
        tot_doc_toks = sum(len(t) for t in doc_tok_lists)

        _sync(self.device)
        t0 = time.perf_counter()

        if use_prefix_d0 and doc_ids:
            d0 = doc_ids[0]
            v0 = self._docs[d0][0]
            if (d0, v0) not in self._prefix_cache:
                self.prewarm_prefix(d0)
            base_cache, _ = self._prefix_cache[(d0, v0)]
            cache = clone_dynamic_cache(base_cache, self.text_config)
            rem_toks: list[int] = []
            for tl in doc_tok_lists[1:]:
                rem_toks.extend(tl)
            recomp = len(rem_toks)
            ff = len(doc_tok_lists[0])
            tail_ids = torch.tensor([rem_toks + q_toks], device=self.device, dtype=torch.long)
            out = self.text_model(input_ids=tail_ids, cache=cache, use_cache=True)
            src = "prefix_hit"
        else:
            all_toks = list(self.sys_tokens)
            for tl in doc_tok_lists:
                all_toks.extend(tl)
            all_toks.extend(q_toks)
            recomp = tot_doc_toks
            ff = 0
            ids = torch.tensor([all_toks], device=self.device, dtype=torch.long)
            out = self.text_model(input_ids=ids, use_cache=True)
            cache = out.past_key_values if hasattr(out, "past_key_values") and out.past_key_values is not None else out.cache
            src = "cold_full"

        last_logits = self.lm_head(out.last_hidden_state[:, -1, :]).float()
        _sync(self.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids, ans_txt = self._greedy_decode(last_logits, cache, max_tokens=max_tokens)
        _sync(self.device)
        tot_ms = (time.perf_counter() - t0) * 1000.0

        return QueryOutcomeTorch(
            answer_text=ans_txt,
            output_token_ids=gen_ids,
            ttft_ms=ttft_ms,
            total_ms=tot_ms,
            doc_tokens_total=tot_doc_toks,
            doc_tokens_recomputed=recomp,
            doc_tokens_fastforwarded=ff,
            source=src,
            selected_pages=[],
            final_logits=last_logits.detach().cpu() if return_logits else None,
        )


class TorchLmfKvHybridEngine:
    """Modular position-independent KV + exact/compressed affine GDN engine in PyTorch bf16."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        acl: AclProvider,
        *,
        system_prefix: str = "",
        page_size: int = 256,
        refresh_ratio: float | None = 0.15,
        boundary_tokens: int = 8,
        passage_tail_seam: int | None = 8,
        gdn_storage: GdnStorageMode = "lowrank_int8",
        lowrank_r: int = 16,
        active_threshold: float = 0.01,
        operator_dtype: torch.dtype = torch.bfloat16,
        build_page_gdn: bool = True,
        build_both_tail: bool = False,
        clock: Clock | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.text_model, self.lm_head, self.text_config = unwrap_text_model(model)
        self.device = next(self.text_model.parameters()).device
        self.dtype = next(self.text_model.parameters()).dtype
        self.acl = acl
        self.auth = LeaseAuthorizer(acl, clock=clock)
        self.system_prefix = system_prefix
        self.sys_tokens: list[int] = tokenizer.encode(system_prefix) if system_prefix else []
        self.page_size = page_size
        self.refresh_ratio = refresh_ratio
        self.boundary_tokens = boundary_tokens
        self.passage_tail_seam = passage_tail_seam
        self.gdn_storage = gdn_storage
        self.lowrank_r = lowrank_r
        self.active_threshold = active_threshold
        self.operator_dtype = operator_dtype
        self.build_page_gdn = build_page_gdn
        self.build_both_tail = build_both_tail

        layer_types = getattr(self.text_config, "layer_types", None)
        self.n_layers = int(self.text_config.num_hidden_layers)
        if layer_types is not None and "linear_attention" in layer_types:
            self.is_hybrid = True
            self.linear_indices = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
            self.full_indices = [i for i, lt in enumerate(layer_types) if lt != "linear_attention"]
        else:
            self.is_hybrid = False
            self.linear_indices = []
            self.full_indices = list(range(self.n_layers))

        self._docs: dict[str, tuple[int, str, list[int]]] = {}
        self._tier1: dict[tuple[str, int], CompiledDocTorch] = {}
        self._sys_cache: DynamicCache = self._build_sys_cache()

    @torch.no_grad()
    def _build_sys_cache(self) -> DynamicCache:
        if not self.sys_tokens:
            return DynamicCache(config=self.text_config)
        ids = torch.tensor([self.sys_tokens], device=self.device, dtype=torch.long)
        out = self.text_model(input_ids=ids, use_cache=True)
        return out.past_key_values if hasattr(out, "past_key_values") and out.past_key_values is not None else out.cache

    def put_document(self, doc_id: str, text: str) -> int:
        prev_v = self._docs[doc_id][0] if doc_id in self._docs else 0
        v = prev_v + 1
        toks = self.tokenizer.encode(text, add_special_tokens=False)
        self._docs[doc_id] = (v, text, toks)
        return v

    @torch.no_grad()
    def _precompute_gdn_streams(
        self,
        layer_inputs: dict[int, torch.Tensor],
        sys_convs: dict[int, torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Compute full-passage (K, V, g, beta, full_conv_in) once across all linear layers.

        Returns tensors shaped:
          K_all: [L_lin, L, H_v, D_k], V_all: [L_lin, L, H_v, D_v],
          g_all: [L_lin, L, H_v], beta_all: [L_lin, L, H_v],
          conv_in_all: [L_lin, 1, C, k_conv + L], k_conv: int
        """
        k_list, v_list, g_list, b_list, cin_list = [], [], [], [], []
        k_conv_out = 4
        for li in self.linear_indices:
            layer_module = self.text_model.layers[li]
            la = layer_module.linear_attn
            normed = layer_module.input_layernorm(layer_inputs[li])  # [1, L, H]
            b_sz, seq_len, _ = normed.shape
            mixed_qkv = la.in_proj_qkv(normed).transpose(1, 2)  # [1, C, L]
            b_g = la.in_proj_b(normed)
            a_g = la.in_proj_a(normed)
            k_conv = int(la.conv1d.kernel_size[0])
            k_conv_out = k_conv
            c0 = sys_convs[li]
            if c0 is not None:
                full_conv_in = torch.cat([c0, mixed_qkv], dim=-1)
            else:
                full_conv_in = F.pad(mixed_qkv, (k_conv, 0), value=0.0)
            conv_out = causal_conv1d_fn(
                full_conv_in, la.conv1d.weight.squeeze(1), la.conv1d.bias, activation=la.activation
            )[..., -seq_len:].transpose(1, 2)
            _, key, value = torch.split(conv_out, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
            key = key.reshape(b_sz, seq_len, la.num_k_heads, la.head_k_dim)
            value = value.reshape(b_sz, seq_len, la.num_v_heads, la.head_v_dim)
            if la.num_v_heads // la.num_k_heads > 1:
                key = key.repeat_interleave(la.num_v_heads // la.num_k_heads, dim=2)
            beta = b_g.sigmoid()
            g = -la.A_log.float().exp() * F.softplus(a_g.float() + la.dt_bias)
            k_list.append(key[0])
            v_list.append(value[0])
            g_list.append(g[0])
            b_list.append(beta[0])
            cin_list.append(full_conv_in)
        return (
            torch.stack(k_list, dim=0),
            torch.stack(v_list, dim=0),
            torch.stack(g_list, dim=0),
            torch.stack(b_list, dim=0),
            torch.stack(cin_list, dim=0),
            k_conv_out,
        )

    @torch.no_grad()
    def _extract_gdn_affine_batched(
        self,
        k_span: torch.Tensor,
        v_span: torch.Tensor,
        g_span: torch.Tensor,
        beta_span: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract exact within-layer (P, U) for all L_lin layers (sub-batched when B*H_v*L exceeds 1.5M)."""
        n_lin, seq_len, h_v, d_k = k_span.shape
        eye = torch.eye(d_k, device=self.device, dtype=torch.float32).view(1, 1, d_k, d_k).expand(n_lin, h_v, d_k, d_k).contiguous()
        zeros_s0 = torch.zeros_like(eye)
        zeros_v = torch.zeros_like(v_span)

        k_both = torch.cat([k_span, k_span], dim=0)
        v_both = torch.cat([zeros_v, v_span], dim=0)
        g_both = torch.cat([g_span, g_span], dim=0)
        b_both = torch.cat([beta_span, beta_span], dim=0)
        s0_both = torch.cat([eye, zeros_s0], dim=0)

        # Adaptive sub-batch so chunk_b * h_v * seq_len <= 1_500_000 (~3 GB peak inside torch_chunk_gated_delta_rule, never OOM on 10k-tok passages)
        max_b = max(1, int(1_500_000 // max(1, h_v * seq_len)))
        chunk_b = min(2 * n_lin, max_b)
        if chunk_b >= 2 * n_lin:
            _, final_both = torch_chunk_gated_delta_rule(
                k_both, k_both, v_both, g=g_both, beta=b_both,
                initial_state=s0_both, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            assert final_both is not None
            return final_both[:n_lin], final_both[n_lin:]
        outs = []
        for b0 in range(0, 2 * n_lin, chunk_b):
            b1 = min(2 * n_lin, b0 + chunk_b)
            _, fb = torch_chunk_gated_delta_rule(
                k_both[b0:b1], k_both[b0:b1], v_both[b0:b1], g=g_both[b0:b1], beta=b_both[b0:b1],
                initial_state=s0_both[b0:b1], output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            assert fb is not None
            outs.append(fb)
        final_both = torch.cat(outs, dim=0)
        return final_both[:n_lin], final_both[n_lin:]

    def _authorize_docs(self, principal: str, doc_ids: list[str]) -> tuple[str, ...]:
        docs = [
            (d, self._docs[d][0], hashlib.sha256(self._docs[d][1].encode("utf-8")).hexdigest()) if d in self._docs else None
            for d in doc_ids
        ]
        return self.auth.authorize_and_mint(principal, docs, doc_ids)

    @torch.no_grad()
    def prewarm_document(self, principal: str, doc_id: str) -> tuple[str, int]:
        self._authorize_docs(principal, [doc_id])
        v, _, toks = self._docs[doc_id]
        key = (doc_id, v)
        if key in self._tier1:
            return key

        _sync(self.device)
        t0 = time.perf_counter()

        sys_len = len(self.sys_tokens)
        cache = clone_dynamic_cache(self._sys_cache, self.text_config)
        doc_len = len(toks)
        ids = torch.tensor([toks], device=self.device, dtype=torch.long)

        # Capture layer input hidden states only when extracting affine GDN operators
        need_gdn_extract = self.is_hybrid and (self.build_page_gdn or self.passage_tail_seam is not None)
        layer_inputs: dict[int, torch.Tensor] = {}
        hooks = []
        if need_gdn_extract:
            for li in self.linear_indices:
                def _make_hook(idx: int):
                    def _hook(_mod, inp):
                        layer_inputs[idx] = inp[0].detach()
                    return _hook
                hooks.append(self.text_model.layers[li].register_forward_pre_hook(_make_hook(li)))

        try:
            _ = self.text_model(input_ids=ids, cache=cache, use_cache=True)
        finally:
            for h in hooks:
                h.remove()

        # Extract per-page KV (shifted back to offset 0? No: compiled at offset sys_len, so delta = target_pos - sys_len!)
        # Store keys at exact compiled position (sys_len + local_idx), so relocating to target_start shifts by (target_start - sys_len)!
        full_keys = [_get_kv_from_cache(cache, fi)[0][..., sys_len : sys_len + doc_len, :].clone() for fi in self.full_indices]
        full_vals = [_get_kv_from_cache(cache, fi)[1][..., sys_len : sys_len + doc_len, :].clone() for fi in self.full_indices]

        # Build pages (precompute all-layer GDN streams ONCE per passage if needed)
        pages: list[CompiledPageTorch] = []
        sys_convs = {
            li: (_get_lin_from_cache(self._sys_cache, li)[0].clone() if self.sys_tokens else None)
            for li in self.linear_indices
        }
        gdn_streams = self._precompute_gdn_streams(layer_inputs, sys_convs) if need_gdn_extract else None

        n_pages = max(1, (doc_len + self.page_size - 1) // self.page_size)
        for p_idx in range(n_pages):
            s = p_idx * self.page_size
            e = min(doc_len, s + self.page_size)
            p_toks = toks[s:e]
            pk = torch.stack([fk[..., s:e, :] for fk in full_keys], dim=0)  # [L_full, 1, n_kv, P, D]
            pv = torch.stack([fv[..., s:e, :] for fv in full_vals], dim=0)
            pk_zero = torch.stack(
                [_rope_shift_keys_torch(fk[..., s:e, :], -(sys_len + s), self.text_model.rotary_emb, self.is_hybrid) for fk in full_keys],
                dim=0,
            )  # [L_full, 1, n_kv, P, D]
            centroid = F.normalize(pk_zero[:, 0].float().mean(dim=-2), dim=-1)  # [L_full, n_kv, D]
            first_v_last = pv[-1, 0, :, 0, :].float().clone()  # [n_kv, D]

            conv_tail_stack = None
            p_dense = None
            u_dense = None
            comp_op = None
            if self.is_hybrid and self.build_page_gdn:
                assert gdn_streams is not None
                k_all, v_all, g_all, b_all, cin_all, k_conv = gdn_streams
                p_stack, u_stack = self._extract_gdn_affine_batched(
                    k_all[:, s:e], v_all[:, s:e], g_all[:, s:e], b_all[:, s:e]
                )
                conv_tail_stack = cin_all[..., e : e + k_conv].clone()  # [L_lin, 1, C, K]
                if self.gdn_storage == "dense":
                    p_dense = p_stack.to(self.operator_dtype)
                    u_dense = u_stack.to(self.operator_dtype)
                else:
                    comp_op = compress_gdn_affine(
                        p_stack, u_stack, mode=self.gdn_storage, rank=self.lowrank_r, active_threshold=self.active_threshold
                    )

            pages.append(
                CompiledPageTorch(
                    page_idx=p_idx,
                    tokens=p_toks,
                    keys=pk,
                    values=pv,
                    key_centroid=centroid,
                    conv_tail=conv_tail_stack,
                    gdn_P=p_dense,
                    gdn_U=u_dense,
                    gdn_comp=comp_op,
                    first_tok_v_last=first_v_last,
                )
            )

        # Full-passage exit state (LinearKV) and excluded-seam tail operator (HYPIC)
        exit_conv = None
        exit_gdn_S = None
        tail_P = None
        tail_U = None
        tail_comp = None
        seam_w = 0
        if self.is_hybrid:
            ec_list, es_list = [], []
            for li in self.linear_indices:
                c_e, s_e = _get_lin_from_cache(cache, li)
                assert c_e is not None and s_e is not None
                ec_list.append(c_e.clone())
                es_list.append(s_e[0].to(self.operator_dtype).clone())
            exit_conv = torch.stack(ec_list, dim=0)
            exit_gdn_S = torch.stack(es_list, dim=0)

            if self.passage_tail_seam is not None and doc_len > self.passage_tail_seam:
                assert gdn_streams is not None
                seam_w = self.passage_tail_seam
                k_all, v_all, g_all, b_all, _, _ = gdn_streams
                tp_stack, tu_stack = self._extract_gdn_affine_batched(
                    k_all[:, seam_w:], v_all[:, seam_w:], g_all[:, seam_w:], b_all[:, seam_w:]
                )
                if self.gdn_storage == "dense" or self.build_both_tail:
                    tail_P = tp_stack.to(self.operator_dtype)
                    tail_U = tu_stack.to(self.operator_dtype)
                if self.gdn_storage != "dense" or self.build_both_tail:
                    tail_comp = compress_gdn_affine(
                        tp_stack,
                        tu_stack,
                        mode="lowrank_int8" if self.gdn_storage == "dense" else self.gdn_storage,
                        rank=self.lowrank_r,
                        active_threshold=self.active_threshold,
                    )

        _sync(self.device)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        art = CompiledDocTorch(
            doc_id=doc_id,
            version=v,
            tokens=list(toks),
            pages=pages,
            exit_conv=exit_conv,
            exit_gdn_S=exit_gdn_S,
            tail_seam_w=seam_w,
            tail_P=tail_P,
            tail_U=tail_U,
            tail_comp=tail_comp,
            compile_ms=compile_ms,
        )
        self._tier1[key] = art
        return key

    @property
    def tier1_kv_nbytes(self) -> int:
        return sum(a.kv_nbytes for a in self._tier1.values())

    @property
    def tier1_gdn_state_nbytes(self) -> int:
        return sum(a.gdn_state_nbytes for a in self._tier1.values())

    @property
    def tier1_gdn_operator_nbytes(self) -> int:
        return sum(a.gdn_operator_nbytes for a in self._tier1.values())

    @property
    def tier1_hypic_dense_state_nbytes(self) -> int:
        return sum(a.hypic_dense_state_nbytes for a in self._tier1.values())

    @property
    def tier1_hypic_dense_operator_nbytes(self) -> int:
        return sum(a.hypic_dense_operator_nbytes for a in self._tier1.values())

    @property
    def tier1_hypic_comp_state_nbytes(self) -> int:
        return sum(a.hypic_comp_state_nbytes for a in self._tier1.values())

    @property
    def tier1_hypic_comp_operator_nbytes(self) -> int:
        return sum(a.hypic_comp_operator_nbytes for a in self._tier1.values())

    @property
    def tier1_linearkv_nbytes(self) -> int:
        return sum(a.linearkv_state_nbytes for a in self._tier1.values())

    @torch.no_grad()
    def _score_pages_query(self, arts: list[CompiledDocTorch], q_toks: list[int]) -> list[tuple[int, int, float]]:
        """Score relocated pages (doc_idx >= 1) via query-suffix cosine similarity at the first full-attention layer."""
        # Fast query projection at the first full-attention layer from raw suffix embeddings (zero extra context forward)
        q_ids = torch.tensor([q_toks], device=self.device, dtype=torch.long)
        h_q = self.text_model.embed_tokens(q_ids)  # [1, Q, H]
        # Score using the first full-attention layer (fast, query-dependent, no context pass)
        fi_idx = 0
        fi = self.full_indices[fi_idx]
        fa_layer = self.text_model.layers[fi]
        fa = fa_layer.self_attn
        normed = fa_layer.input_layernorm(h_q)
        q_out = fa.q_proj(normed)
        head_dim = fa.head_dim
        n_kv = int(self.text_config.num_key_value_heads)
        n_h = int(self.text_config.num_attention_heads)
        if q_out.shape[-1] == 2 * n_h * head_dim:
            qq, _ = torch.chunk(q_out.view(1, len(q_toks), n_h, head_dim * 2), 2, dim=-1)
        else:
            qq = q_out.view(1, len(q_toks), n_h, head_dim)
        if hasattr(fa, "q_norm") and fa.q_norm is not None:
            qq = fa.q_norm(qq)
        # Group-mean over GQA groups -> [n_kv, head_dim]
        qq_g = qq[0].float().view(len(q_toks), n_kv, n_h // n_kv, head_dim).mean(dim=(0, 2))
        qq_g = F.normalize(qq_g, dim=-1)  # [n_kv, D]

        scored: list[tuple[int, int, float]] = []
        for d_i in range(1, len(arts)):
            for pg in arts[d_i].pages:
                cent = pg.key_centroid[fi_idx]  # [n_kv, D]
                sc = float((qq_g * cent).sum(dim=-1).mean().item())
                scored.append((d_i, pg.page_idx, sc))
        return scored

    @torch.no_grad()
    def _score_pages_cacheblend(
        self, arts: list[CompiledDocTorch], base_cache: DynamicCache
    ) -> list[tuple[int, int, float]]:
        """CacheBlend-style page scoring via first-token value-deviation at the last full-attention layer."""
        scored: list[tuple[int, int, float]] = []
        fi_last = self.full_indices[-1]
        for d_i in range(1, len(arts)):
            for pg in arts[d_i].pages:
                if pg.first_tok_v_last is None:
                    scored.append((d_i, pg.page_idx, 0.0))
                    continue
                # Quick 1-token probe against d0 cache to measure cross-context sensitivity of page's entry token
                probe_cache = clone_dynamic_cache(base_cache, self.text_config)
                inp = torch.tensor([[pg.tokens[0]]], device=self.device, dtype=torch.long)
                _ = self.text_model(input_ids=inp, cache=probe_cache, use_cache=True)
                _, v_live = _get_kv_from_cache(probe_cache, fi_last)
                v_new = v_live[0, :, -1, :].float()
                diff = float((v_new - pg.first_tok_v_last).abs().mean().item())
                scored.append((d_i, pg.page_idx, diff))
        return scored

    def _append_page_kv(self, cache: DynamicCache, pg: CompiledPageTorch, delta: int) -> None:
        for idx, fi in enumerate(self.full_indices):
            k_old, v_old = _get_kv_from_cache(cache, fi)
            k_sh = _rope_shift_keys_torch(pg.keys[idx], delta, self.text_model.rotary_emb, self.is_hybrid)
            v_pg = pg.values[idx]
            if k_old is None:
                _set_kv_in_cache(cache, fi, k_sh.clone(), v_pg.clone())
            else:
                _set_kv_in_cache(cache, fi, torch.cat([k_old, k_sh], dim=-2), torch.cat([v_old, v_pg], dim=-2))

    def _append_span_kv(
        self, cache: DynamicCache, art: CompiledDocTorch, start_local: int, target_start: int
    ) -> None:
        """Append cached KV from local token `start_local` to end of `art`, shifted to `target_start`."""
        sys_len = len(self.sys_tokens)
        delta = target_start - sys_len
        pos = 0
        for pg in art.pages:
            p_end = pos + pg.num_tokens
            if p_end <= start_local:
                pos = p_end
                continue
            lo = max(0, start_local - pos)
            for idx, fi in enumerate(self.full_indices):
                k_old, v_old = _get_kv_from_cache(cache, fi)
                k_slice = pg.keys[idx][..., lo:, :]
                v_slice = pg.values[idx][..., lo:, :]
                k_sh = _rope_shift_keys_torch(k_slice, delta, self.text_model.rotary_emb, self.is_hybrid)
                if k_old is None:
                    _set_kv_in_cache(cache, fi, k_sh.clone(), v_slice.clone())
                else:
                    _set_kv_in_cache(cache, fi, torch.cat([k_old, k_sh], dim=-2), torch.cat([v_old, v_slice], dim=-2))
            pos = p_end

    def _fastforward_page_gdn(self, cache: DynamicCache, pg: CompiledPageTorch, new_cum_len: int, propagate: bool) -> None:
        if not self.is_hybrid:
            return
        if propagate:
            s_in_list = []
            for li in self.linear_indices:
                _, s_cur = _get_lin_from_cache(cache, li)
                assert s_cur is not None
                s_in_list.append(s_cur[0])
            s_in = torch.stack(s_in_list, dim=0)  # [L_lin, H_v, D_k, D_v]
            if pg.gdn_comp is not None:
                s_out = pg.gdn_comp.apply(s_in)
            else:
                assert pg.gdn_P is not None and pg.gdn_U is not None
                s_out = torch.matmul(pg.gdn_P.float(), s_in.float()) + pg.gdn_U.float()
        else:
            if pg.gdn_comp is not None:
                s_out = pg.gdn_comp.dequant_u()
            else:
                assert pg.gdn_U is not None
                s_out = pg.gdn_U.float()
        assert pg.conv_tail is not None
        for idx, li in enumerate(self.linear_indices):
            _set_lin_in_cache(cache, li, pg.conv_tail[idx], s_out[idx].unsqueeze(0), new_cum_len)

    @torch.no_grad()
    def _run_tokens(self, tokens: list[int], cache: DynamicCache) -> torch.Tensor:
        ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
        out = self.text_model(input_ids=ids, cache=cache, use_cache=True)
        return out.last_hidden_state

    @torch.no_grad()
    def _greedy_decode(self, last_logits: torch.Tensor, cache: DynamicCache, max_tokens: int) -> tuple[list[int], str]:
        eos_ids = set()
        if self.tokenizer.eos_token_id is not None:
            if isinstance(self.tokenizer.eos_token_id, (list, tuple)):
                eos_ids.update(self.tokenizer.eos_token_id)
            else:
                eos_ids.add(int(self.tokenizer.eos_token_id))
        gen_ids: list[int] = []
        nxt = int(torch.argmax(last_logits[0]).item())
        for _ in range(max_tokens):
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            if len(gen_ids) >= max_tokens:
                break
            h = self._run_tokens([nxt], cache)
            logits = self.lm_head(h[:, -1, :])
            nxt = int(torch.argmax(logits[0]).item())
        return gen_ids, self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def query(
        self,
        principal: str,
        doc_ids: list[str],
        query_suffix: str,
        *,
        mode: LinkMode = "full",
        max_tokens: int = 24,
        return_logits: bool = False,
        fixed_selected_pages: set[tuple[int, int]] | None = None,
    ) -> QueryOutcomeTorch:
        self._authorize_docs(principal, doc_ids)
        arts = [self._tier1[self.prewarm_document(principal, d)] for d in doc_ids]
        q_toks = self.tokenizer.encode(query_suffix, add_special_tokens=False)
        tot_doc_toks = sum(a.num_tokens for a in arts)
        sys_len = len(self.sys_tokens)

        _sync(self.device)
        t0 = time.perf_counter()

        cache = clone_dynamic_cache(self._sys_cache, self.text_config)
        cur_pos = sys_len
        recomp = 0
        ff = 0
        selected_info: list[tuple[str, int, float]] = []

        if self.is_hybrid and mode == "boundary":
            raise ValueError(
                "mode='boundary' is supported for pure-Transformer controls only; hybrid models must "
                "specify how the recurrent tail is updated (e.g. 'hypic_dense', 'hypic_lowrank', 'linearkv_seam')."
            )
        # Cache-substitution diagnostic modes (`causal_reset_gdn` = ResetGDN; `causal_block_attn` = IsolatedKV-Splice)
        if mode == "causal_reset_gdn":
            # Sequential cross-passage attention, resetting GDN/conv state to sys_cache before each relocated passage (d_i >= 1)
            for d_i, art in enumerate(arts):
                if d_i >= 1 and self.is_hybrid:
                    for li in self.linear_indices:
                        c0, s0 = _get_lin_from_cache(self._sys_cache, li)
                        if c0 is not None and s0 is not None:
                            _set_lin_in_cache(cache, li, c0, s0, cur_pos)
                        else:
                            layer = cache.layers[li]
                            if layer.is_recurrent_states_initialized[0]:
                                layer.recurrent_states[0].zero_()
                                layer.conv_states[0].zero_()
                self._run_tokens(art.tokens, cache)
                cur_pos += art.num_tokens
                recomp += art.num_tokens
        elif mode == "causal_block_attn":
            # IsolatedKV-Splice diagnostic: run unrestricted document segment for final GDN/conv state,
            # then replace all documents' full-attention KV (including d0) with independently compiled RoPE-shifted KV.
            seq_cache = clone_dynamic_cache(self._sys_cache, self.text_config)
            all_doc_toks: list[int] = []
            for art in arts:
                all_doc_toks.extend(art.tokens)
            self._run_tokens(all_doc_toks, seq_cache)
            # Now splice per-doc independent shifted KV onto cache, copying exact unbroken GDN exit states from seq_cache
            for art in arts:
                self._append_span_kv(cache, art, 0, cur_pos)
                cur_pos += art.num_tokens
                ff += art.num_tokens
            if self.is_hybrid:
                for li in self.linear_indices:
                    c_s, s_s = _get_lin_from_cache(seq_cache, li)
                    _set_lin_in_cache(cache, li, c_s, s_s, cur_pos)
        else:
            # Document 0 is always at its compiled offset sys_len -> zero recompute!
            if arts:
                art0 = arts[0]
                self._append_span_kv(cache, art0, 0, cur_pos)
                cur_pos += art0.num_tokens
                ff += art0.num_tokens
                if self.is_hybrid:
                    assert art0.exit_conv is not None and art0.exit_gdn_S is not None
                    for idx, li in enumerate(self.linear_indices):
                        _set_lin_in_cache(cache, li, art0.exit_conv[idx], art0.exit_gdn_S[idx].float().unsqueeze(0), cur_pos)

            # Determine selected pages for page-level refresh modes
            sel_set: set[tuple[int, int]] = set()
            if mode in ("full", "no_gdn_prop", "cacheblend", "cacheblend_no_gdn"):
                if fixed_selected_pages is not None:
                    sel_set = set(fixed_selected_pages)
                    for d_i, p_i in sorted(sel_set):
                        selected_info.append((arts[d_i].doc_id, p_i, 1.0))
                elif self.refresh_ratio is not None and self.refresh_ratio >= 0.999:
                    for d_i in range(1, len(arts)):
                        for pg in arts[d_i].pages:
                            sel_set.add((d_i, pg.page_idx))
                            selected_info.append((arts[d_i].doc_id, pg.page_idx, 1.0))
                elif self.refresh_ratio is not None and self.refresh_ratio > 0.0 and len(arts) > 1:
                    reloc_toks = sum(a.num_tokens for a in arts[1:])
                    budget_toks = max(1, int(round(self.refresh_ratio * tot_doc_toks)))
                    if mode in ("cacheblend", "cacheblend_no_gdn"):
                        scored = self._score_pages_cacheblend(arts, cache)
                    else:
                        scored = self._score_pages_query(arts, q_toks)
                    scored.sort(key=lambda t: t[2], reverse=True)
                    used = 0
                    for d_i, p_i, sc in scored:
                        pt = arts[d_i].pages[p_i].num_tokens
                        if used == 0 or used + pt <= budget_toks:
                            sel_set.add((d_i, p_i))
                            selected_info.append((arts[d_i].doc_id, p_i, round(sc, 4)))
                            used += pt
                        if used >= budget_toks:
                            break

            # Link relocated documents d_i >= 1
            for d_i in range(1, len(arts)):
                art = arts[d_i]
                if mode in ("hypic_dense", "hypic_lowrank", "linearkv_zero", "linearkv_seam", "boundary"):
                    w = 0 if mode == "linearkv_zero" else min(self.boundary_tokens, art.num_tokens)
                    if w > 0:
                        self._run_tokens(art.tokens[:w], cache)
                        cur_pos += w
                        recomp += w
                    rem = art.num_tokens - w
                    if rem > 0:
                        self._append_span_kv(cache, art, w, cur_pos - w)
                        cur_pos += rem
                        ff += rem
                        if self.is_hybrid:
                            assert art.exit_conv is not None
                            if mode in ("linearkv_zero", "linearkv_seam"):
                                # Exit-overwrite control: overwrite with isolated exit_gdn_S after the seam (distinct from published LinearKV Alg. 1)
                                assert art.exit_gdn_S is not None
                                s_exit = art.exit_gdn_S.float()
                                for idx, li in enumerate(self.linear_indices):
                                    _set_lin_in_cache(cache, li, art.exit_conv[idx], s_exit[idx].unsqueeze(0), cur_pos)
                            elif mode == "hypic_dense":
                                assert art.tail_P is not None and art.tail_U is not None and art.tail_seam_w == w
                                s_in = torch.stack([_get_lin_from_cache(cache, li)[1][0] for li in self.linear_indices], dim=0)
                                s_out = torch.matmul(art.tail_P.float(), s_in.float()) + art.tail_U.float()
                                for idx, li in enumerate(self.linear_indices):
                                    _set_lin_in_cache(cache, li, art.exit_conv[idx], s_out[idx].unsqueeze(0), cur_pos)
                            elif mode == "hypic_lowrank":
                                assert art.tail_comp is not None and art.tail_seam_w == w
                                s_in = torch.stack([_get_lin_from_cache(cache, li)[1][0] for li in self.linear_indices], dim=0)
                                s_out = art.tail_comp.apply(s_in)
                                for idx, li in enumerate(self.linear_indices):
                                    _set_lin_in_cache(cache, li, art.exit_conv[idx], s_out[idx].unsqueeze(0), cur_pos)
                elif mode == "cacheblend_token" and not self.is_hybrid:
                    # Wide-seam prefix control: recomputes the leading `ratio * art.num_tokens` tokens of each relocated passage + cached tail
                    ratio = self.refresh_ratio if self.refresh_ratio is not None else 0.165
                    k_re = max(1, min(art.num_tokens, int(round(ratio * art.num_tokens))))
                    self._run_tokens(art.tokens[:k_re], cache)
                    cur_pos += k_re
                    recomp += k_re
                    if k_re < art.num_tokens:
                        self._append_span_kv(cache, art, k_re, cur_pos - k_re)
                        cur_pos += art.num_tokens - k_re
                        ff += art.num_tokens - k_re
                else:
                    # Page-level linking (zero, full, no_gdn_prop, cacheblend, cacheblend_no_gdn)
                    doc_start = cur_pos
                    propagate = mode not in ("no_gdn_prop", "cacheblend_no_gdn")
                    for pg in art.pages:
                        if (d_i, pg.page_idx) in sel_set:
                            self._run_tokens(pg.tokens, cache)
                            cur_pos += pg.num_tokens
                            recomp += pg.num_tokens
                        else:
                            delta = doc_start - sys_len
                            self._append_page_kv(cache, pg, delta)
                            cur_pos += pg.num_tokens
                            ff += pg.num_tokens
                            self._fastforward_page_gdn(cache, pg, cur_pos, propagate=propagate)

        # Prefill query suffix
        h_q = self._run_tokens(q_toks, cache)
        last_logits = self.lm_head(h_q[:, -1, :]).float()
        _sync(self.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids, ans_txt = self._greedy_decode(last_logits, cache, max_tokens=max_tokens)
        _sync(self.device)
        tot_ms = (time.perf_counter() - t0) * 1000.0

        return QueryOutcomeTorch(
            answer_text=ans_txt,
            output_token_ids=gen_ids,
            ttft_ms=ttft_ms,
            total_ms=tot_ms,
            doc_tokens_total=tot_doc_toks,
            doc_tokens_recomputed=recomp,
            doc_tokens_fastforwarded=ff,
            source="tier1_linked",
            selected_pages=selected_info,
            final_logits=last_logits.detach().cpu() if return_logits else None,
        )
