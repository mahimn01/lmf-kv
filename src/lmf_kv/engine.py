"""Hybrid & pure-Transformer modular KV + compressed affine GatedDeltaNet engine on MLX."""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import mlx.core as mx
import numpy as np
from mlx import nn

try:
    from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
except ImportError:
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache

from .acl import AclProvider, Clock, LeaseAuthorizer
from .hybrid_ops import (
    CompiledDocumentArtifact,
    CompiledHybridPage,
    CompressedGdnPage,
    GdnStorageMode,
    advance_page_gdn,
    rope_shift_keys,
)
from .page_pool import PAGE_SIZE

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


@dataclass
class StoredDocument:
    doc_id: str
    version: int
    text: str
    sha256_hex: str


@dataclass
class EngineStats:
    total_queries: int = 0
    refused_queries: int = 0
    unauthorized_cache_lookups: int = 0
    tier1_doc_hits: int = 0
    tier1_doc_compiles: int = 0
    tier2_meet_hits: int = 0
    live_prefilled_doc_tokens: int = 0
    fastforwarded_doc_tokens: int = 0
    query_prefilled_tokens: int = 0


@dataclass
class QueryOutcome:
    answer_text: str
    output_token_ids: list[int]
    ttft_ms: float
    total_ms: float
    doc_tokens_total: int
    doc_tokens_recomputed: int
    doc_tokens_fastforwarded: int
    source: str  # "tier2_meet" | "tier1_linked" | "cold_full" | "prefix_hit"
    selected_pages: list[tuple[str, int, float]]
    final_logits: mx.array | None = None


def _extract_gdn_qkvzab(la: nn.Module, normed: mx.array):
    """Support both Qwen3.5 (split projections) and Qwen3-Next (fused qkvz/ba)."""
    b_sz, seq_len, _ = normed.shape
    if hasattr(la, "in_proj_qkv"):
        qkv = la.in_proj_qkv(normed)
        z = la.in_proj_z(normed).reshape(b_sz, seq_len, la.num_v_heads, la.head_v_dim)
        b_g = la.in_proj_b(normed)
        a_g = la.in_proj_a(normed)
        return qkv, z, b_g, a_g
    q, k, v, z, b_g, a_g = la.fix_query_key_value_ordering(
        la.in_proj_qkvz(normed), la.in_proj_ba(normed)
    )
    qkv = mx.concatenate(
        [
            q.reshape(b_sz, seq_len, -1),
            k.reshape(b_sz, seq_len, -1),
            v.reshape(b_sz, seq_len, -1),
        ],
        axis=-1,
    )
    return qkv, z, b_g, a_g


def _attn_head_counts(fa: nn.Module) -> tuple[int, int]:
    n_h = int(getattr(fa, "num_attention_heads", getattr(fa, "n_heads", 0)))
    n_kv = int(getattr(fa, "num_key_value_heads", getattr(fa, "n_kv_heads", 0)))
    return n_h, n_kv


def _project_q_and_k(
    fa_layer: nn.Module, h: mx.array, offset: int
) -> tuple[mx.array, mx.array]:
    """Project RoPE-encoded queries and keys from an MLX full-attention layer."""
    fa = fa_layer.self_attn
    n_h, n_kv = _attn_head_counts(fa)
    normed = fa_layer.input_layernorm(h)
    b_sz, seq_len, _ = normed.shape

    kk = fa.k_proj(normed).reshape(b_sz, seq_len, n_kv, -1)
    head_dim = kk.shape[-1]
    if hasattr(fa, "k_norm") and fa.k_norm is not None:
        kk = fa.k_norm(kk)
    kk = fa.rope(kk.transpose(0, 2, 1, 3), offset=offset)

    q_proj_out = fa.q_proj(normed)
    if q_proj_out.shape[-1] == 2 * n_h * head_dim:
        qq, _ = mx.split(
            q_proj_out.reshape(b_sz, seq_len, n_h, -1),
            2,
            axis=-1,
        )
    else:
        qq = q_proj_out.reshape(b_sz, seq_len, n_h, -1)
    if hasattr(fa, "q_norm") and fa.q_norm is not None:
        qq = fa.q_norm(qq)
    qq = fa.rope(qq.transpose(0, 2, 1, 3), offset=offset)
    return qq, kk


def _clone_cache_shallow(template_cache: list[Any], total_alloc: int = 0) -> list[Any]:
    """Clone an MLX prompt cache into pre-allocated buffers without Python copy.deepcopy."""
    out: list[Any] = []
    for c in template_cache:
        if isinstance(c, KVCache):
            kv = KVCache()
            if c.keys is not None and c.values is not None and c.offset > 0:
                _, n_h, _, d_h = c.keys.shape
                cap = max(total_alloc, c.offset)
                kv.keys = mx.zeros((1, n_h, cap, d_h), dtype=c.keys.dtype)
                kv.values = mx.zeros((1, n_h, cap, d_h), dtype=c.values.dtype)
                kv.keys[..., : c.offset, :] = c.keys[..., : c.offset, :]
                kv.values[..., : c.offset, :] = c.values[..., : c.offset, :]
                kv.offset = c.offset
            elif total_alloc > 0 and c.keys is not None and c.values is not None:
                _, n_h, _, d_h = c.keys.shape
                kv.keys = mx.zeros((1, n_h, total_alloc, d_h), dtype=c.keys.dtype)
                kv.values = mx.zeros((1, n_h, total_alloc, d_h), dtype=c.values.dtype)
                kv.offset = 0
            out.append(kv)
        elif isinstance(c, ArraysCache):
            ac = ArraysCache(size=len(c.cache))
            for i, arr in enumerate(c.cache):
                ac[i] = arr
            out.append(ac)
        else:
            import copy

            out.append(copy.deepcopy(c))
    return out


class LmfKvHybridEngine:
    """Modular position-independent KV + compressed affine GatedDeltaNet serving engine.

    Supports both 3:1 hybrid recurrent-attention backbones (e.g. Qwen3.5-4B/9B) and
    pure full-attention Transformer controls (e.g. Qwen3-4B) under identical APIs.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        acl: AclProvider,
        *,
        system_prefix: str,
        page_size: int = PAGE_SIZE,
        select_pages_per_doc: int = 2,
        refresh_ratio: float | None = None,
        boundary_tokens: int = 16,
        passage_tail_seam: int | None = None,
        gdn_storage: GdnStorageMode = "dense",
        lowrank_r: int = 16,
        active_threshold: float = 0.01,
        enable_tier2: bool = True,
        max_tier2_entries: int = 64,
        operator_dtype: mx.Dtype = mx.bfloat16,
        prefill_step_size: int = 512,
        lease_s: float = 30.0,
        clock: Clock | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
            self.text_model = model.language_model.model
        elif hasattr(model, "model") and hasattr(model.model, "language_model"):
            self.text_model = model.model.language_model
        else:
            self.text_model = model.model

        self.page_size = page_size
        self.select_pages_per_doc = select_pages_per_doc
        self.refresh_ratio = refresh_ratio
        self.boundary_tokens = boundary_tokens
        self.passage_tail_seam = passage_tail_seam
        self.gdn_storage: GdnStorageMode = gdn_storage
        self.lowrank_r = lowrank_r
        self.active_threshold = active_threshold
        self.enable_tier2 = enable_tier2
        self.max_tier2_entries = max_tier2_entries
        self.operator_dtype = operator_dtype
        self.prefill_step_size = prefill_step_size

        self.authorizer = LeaseAuthorizer(acl, lease_s=lease_s, clock=clock)
        self.stats = EngineStats()

        self._docs: dict[str, StoredDocument] = {}
        self._tier1: dict[str, CompiledDocumentArtifact] = {}
        self._tier2: OrderedDict[
            str,
            tuple[
                frozenset[str],
                int,
                tuple[mx.array, mx.array, mx.array | None, mx.array | None, int],
            ],
        ] = OrderedDict()
        self._principal_prompt_cache: dict[str, list[Any]] = {}

        self.linear_indices = tuple(
            i
            for i, layer in enumerate(self.text_model.layers)
            if getattr(layer, "is_linear", False)
        )
        self.attn_indices = tuple(
            i
            for i, layer in enumerate(self.text_model.layers)
            if not getattr(layer, "is_linear", False)
        )
        self.has_linear = len(self.linear_indices) > 0
        self.first_attn_idx = self.attn_indices[0]
        # Routing layer: Layer 3 on Qwen3.5 (first full-attention layer) and Layer 3 on Qwen3-4B
        self.routing_attn_pos = (
            0 if self.has_linear else min(3, len(self.attn_indices) - 1)
        )
        self.routing_attn_idx = self.attn_indices[self.routing_attn_pos]
        # CacheBlend check layer: Layer 3 on Qwen3.5 (first full-attn), Layer 1 on pure Transformers
        self.cacheblend_attn_pos = (
            0 if self.has_linear else min(1, len(self.attn_indices) - 1)
        )
        self.cacheblend_attn_idx = self.attn_indices[self.cacheblend_attn_pos]

        rope_mod = self.text_model.layers[self.first_attn_idx].self_attn.rope
        self.rotary_dim = int(rope_mod.dims)
        self.rope_theta = float(rope_mod.base)

        # Precompute shared system-prefix cache once.
        self.sys_tokens = tuple(
            self.tokenizer.encode(system_prefix, add_special_tokens=False)
        )
        self._sys_cache = make_prompt_cache(self.model)
        if self.sys_tokens:
            self.model(mx.array(self.sys_tokens)[None], cache=self._sys_cache)
            mx.eval([c.state for c in self._sys_cache])

        if self.has_linear:
            self._sys_gdn_S: mx.array | None = mx.stack(
                [self._sys_cache[i][1] for i in self.linear_indices], axis=0
            ).astype(mx.float32)
            self._sys_conv: mx.array | None = mx.stack(
                [self._sys_cache[i][0] for i in self.linear_indices], axis=0
            )
        else:
            self._sys_gdn_S = None
            self._sys_conv = None

        self._sys_keys = mx.stack(
            [
                self._sys_cache[i].keys[..., : len(self.sys_tokens), :]
                for i in self.attn_indices
            ],
            axis=0,
        )
        self._sys_values = mx.stack(
            [
                self._sys_cache[i].values[..., : len(self.sys_tokens), :]
                for i in self.attn_indices
            ],
            axis=0,
        )
        to_eval = [self._sys_keys, self._sys_values]
        if self._sys_gdn_S is not None and self._sys_conv is not None:
            to_eval.extend([self._sys_gdn_S, self._sys_conv])
        mx.eval(*to_eval)

    @property
    def tier1_nbytes(self) -> int:
        return sum(art.nbytes for art in self._tier1.values())

    @property
    def tier1_kv_nbytes(self) -> int:
        return sum(art.kv_nbytes for art in self._tier1.values())

    @property
    def tier1_gdn_nbytes(self) -> int:
        return sum(art.gdn_nbytes for art in self._tier1.values())

    @property
    def tier1_gdn_state_nbytes(self) -> int:
        return sum(art.gdn_state_nbytes for art in self._tier1.values())

    @property
    def tier1_gdn_operator_nbytes(self) -> int:
        return sum(art.gdn_operator_nbytes for art in self._tier1.values())

    @property
    def tier1_hypic_dense_state_nbytes(self) -> int:
        return sum(art.passage_hypic_dense_state_nbytes for art in self._tier1.values())

    @property
    def tier1_hypic_dense_operator_nbytes(self) -> int:
        return sum(art.passage_hypic_dense_operator_nbytes for art in self._tier1.values())

    @property
    def tier1_hypic_dense_nbytes(self) -> int:
        return sum(art.passage_hypic_dense_nbytes for art in self._tier1.values())

    @property
    def tier1_hypic_compressed_state_nbytes(self) -> int:
        return sum(art.passage_hypic_compressed_state_nbytes for art in self._tier1.values())

    @property
    def tier1_hypic_compressed_operator_nbytes(self) -> int:
        return sum(art.passage_hypic_compressed_operator_nbytes for art in self._tier1.values())

    @property
    def tier1_hypic_compressed_nbytes(self) -> int:
        return sum(art.passage_hypic_compressed_nbytes for art in self._tier1.values())

    @property
    def tier1_linearkv_nbytes(self) -> int:
        return sum(art.passage_linearkv_nbytes for art in self._tier1.values())

    @property
    def tier2_nbytes(self) -> int:
        total = 0
        for _, _, (k_c, v_c, g_c, c_c, _) in self._tier2.values():
            total += int(k_c.nbytes + v_c.nbytes)
            if g_c is not None:
                total += int(g_c.nbytes)
            if c_c is not None:
                total += int(c_c.nbytes)
        return total

    def put_document(self, doc_id: str, text: str) -> StoredDocument:
        """Register or update a document, invalidating stale Tier-1/Tier-2 entries."""
        prev = self._docs.get(doc_id)
        version = 1 if prev is None else prev.version + 1
        sha_hex = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc = StoredDocument(
            doc_id=doc_id, version=version, text=text, sha256_hex=sha_hex
        )
        self._docs[doc_id] = doc

        stale_t1 = [k for k, v in self._tier1.items() if v.doc_id == doc_id]
        for k in stale_t1:
            del self._tier1[k]
        stale_t2 = [k for k, (dset, _, _) in self._tier2.items() if doc_id in dset]
        for k in stale_t2:
            del self._tier2[k]
        return doc

    def delete_document(self, doc_id: str) -> None:
        self._docs.pop(doc_id, None)
        stale_t1 = [k for k, v in self._tier1.items() if v.doc_id == doc_id]
        for k in stale_t1:
            del self._tier1[k]
        stale_t2 = [k for k, (dset, _, _) in self._tier2.items() if doc_id in dset]
        for k in stale_t2:
            del self._tier2[k]

    def prewarm_document(self, principal: str, doc_id: str) -> str:
        """Authorize ``principal`` and ensure ``doc_id`` is compiled in Tier-1."""
        d = self._docs.get(doc_id)
        metas = [(d.doc_id, d.version, d.sha256_hex) if d is not None else None]
        cap = self.authorizer.authorize_and_mint(principal, metas, [doc_id])[0]
        if cap not in self._tier1:
            self.stats.tier1_doc_compiles += 1
            self._tier1[cap] = self._compile_document(self._docs[doc_id], cap)
        return cap

    def probe_free_text(self, principal: str, raw_text: str) -> tuple[bool, float]:
        """Execute a free-text prompt lookup isolated under principal-private capability."""
        t0 = time.perf_counter()
        toks = self.tokenizer.encode(raw_text, add_special_tokens=False)
        cap = self.authorizer.principal_text_capability(principal, toks)
        hit = cap in self._principal_prompt_cache
        if not hit:
            c = _clone_cache_shallow(
                self._sys_cache, total_alloc=len(self.sys_tokens) + len(toks) + 8
            )
            if toks:
                self._run_model_chunked(toks, c)
                mx.eval([x.state for x in c])
            self._principal_prompt_cache[cap] = c
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hit, elapsed_ms

    def _run_model_chunked(
        self, token_ids: Sequence[int], cache_obj: list[Any]
    ) -> mx.array:
        step = max(self.prefill_step_size, 64)
        logits: mx.array | None = None
        for st in range(0, len(token_ids), step):
            chunk = token_ids[st : st + step]
            logits = self.model(mx.array(chunk)[None], cache=cache_obj)
        assert logits is not None
        return logits

    def _doc_terminal_gdn(self, art: CompiledDocumentArtifact) -> mx.array:
        assert self.has_linear
        if art.first_pos_gdn_S is not None:
            return art.first_pos_gdn_S
        assert art.pages and art.pages[-1].compressed_gdn is not None
        return art.pages[-1].compressed_gdn.dequant_s_exit()

    def _compile_document(
        self, doc: StoredDocument, capability: str
    ) -> CompiledDocumentArtifact:
        dtoks = tuple(self.tokenizer.encode(doc.text, add_special_tokens=False))
        total_doc = len(dtoks)
        c_cur = _clone_cache_shallow(
            self._sys_cache, total_alloc=len(self.sys_tokens) + total_doc + 8
        )

        # Fast path for pure-Transformer models: single chunked forward pass!
        if not self.has_linear:
            if total_doc > 0:
                self._run_model_chunked(dtoks, c_cur)
                mx.eval([c.state for c in c_cur])
            sys_len = len(self.sys_tokens)
            first_k = mx.stack(
                [
                    c_cur[i].keys[..., sys_len : sys_len + total_doc, :]
                    for i in self.attn_indices
                ],
                axis=0,
            )
            first_v = mx.stack(
                [
                    c_cur[i].values[..., sys_len : sys_len + total_doc, :]
                    for i in self.attn_indices
                ],
                axis=0,
            )
            mx.eval(first_k, first_v)
            compiled_pages: list[CompiledHybridPage] = []
            for st in range(0, total_doc, self.page_size):
                en = min(st + self.page_size, total_doc)
                compiled_pages.append(
                    CompiledHybridPage(
                        tokens=dtoks[st:en],
                        orig_offset=sys_len + st,
                        doc_tok_start=st,
                        doc_tok_end=en,
                        keys=first_k[:, :, :, st:en, :],
                        values=first_v[:, :, :, st:en, :],
                    )
                )
            return CompiledDocumentArtifact(
                doc_id=doc.doc_id,
                version=doc.version,
                capability=capability,
                tokens=dtoks,
                sys_len=sys_len,
                pages=tuple(compiled_pages),
                first_pos_keys=first_k,
                first_pos_values=first_v,
                first_pos_gdn_S=None,
                first_pos_conv=None,
            )

        # Hybrid recurrent-attention compilation: extract within-layer page operators via fused SIMD kernel
        page_bounds = [
            (i, min(i + self.page_size, total_doc))
            for i in range(0, total_doc, self.page_size)
        ]
        sys_len = len(self.sys_tokens)
        cur_off = sys_len
        raw_page_gdn: list[
            tuple[int, int, int, mx.array, mx.array, mx.array, mx.array]
        ] = []

        for doc_st, doc_en in page_bounds:
            ptoks = dtoks[doc_st:doc_en]
            h = self.text_model.embed_tokens(mx.array(ptoks)[None])
            p_list: list[mx.array] = []
            u_list: list[mx.array] = []
            s_exit_list: list[mx.array] = []
            c_list: list[mx.array] = []

            for idx, layer in enumerate(self.text_model.layers):
                cc = c_cur[idx]
                if getattr(layer, "is_linear", False):
                    la = layer.linear_attn
                    normed = layer.input_layernorm(h)
                    qkv, z, b_g, a_g = _extract_gdn_qkvzab(la, normed)
                    conv_state = (
                        mx.zeros(
                            (1, la.conv_kernel_size - 1, la.conv_dim),
                            dtype=normed.dtype,
                        )
                        if cc[0] is None
                        else cc[0]
                    )
                    conv_in = mx.concatenate([conv_state, qkv], axis=1)
                    conv_tail = mx.contiguous(
                        conv_in[:, -(la.conv_kernel_size - 1) :, :]
                    )
                    conv_out = nn.silu(la.conv1d(conv_in))
                    q, k, v = [
                        t.reshape(1, len(ptoks), hh, dd)
                        for t, hh, dd in zip(
                            mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
                            [la.num_k_heads, la.num_k_heads, la.num_v_heads],
                            [la.head_k_dim, la.head_k_dim, la.head_v_dim],
                        )
                    ]
                    inv_scale = la.head_k_dim**-0.5
                    q, k = normalize_qk(q, k, inv_scale=inv_scale, eps=1e-6)

                    s_prev = (
                        mx.zeros(
                            (1, la.num_v_heads, la.head_v_dim, la.head_k_dim),
                            dtype=mx.float32,
                        )
                        if cc[1] is None
                        else cc[1].astype(mx.float32)
                    )
                    y_out, s_after = gated_delta_update(
                        q,
                        k,
                        v,
                        a_g,
                        b_g,
                        la.A_log,
                        la.dt_bias,
                        s_prev,
                    )
                    eye = mx.broadcast_to(
                        mx.eye(la.head_k_dim, dtype=mx.float32),
                        (1, la.num_v_heads, la.head_k_dim, la.head_k_dim),
                    )
                    _, p_mat = gated_delta_update(
                        q,
                        k,
                        mx.zeros_like(v),
                        a_g,
                        b_g,
                        la.A_log,
                        la.dt_bias,
                        eye,
                    )
                    u_mat = s_after.astype(mx.float32) - (
                        s_prev @ p_mat.astype(mx.float32)
                    )

                    cc[0] = conv_tail
                    cc[1] = s_after
                    if hasattr(cc, "advance"):
                        cc.advance(len(ptoks))
                    p_list.append(p_mat)
                    u_list.append(u_mat)
                    s_exit_list.append(s_after.astype(mx.float32))
                    c_list.append(conv_tail)

                    if hasattr(la, "norm"):
                        attn_o = la.out_proj(
                            la.norm(y_out, z).reshape(1, len(ptoks), -1)
                        )
                    else:
                        attn_o = la.out_proj(y_out.reshape(1, len(ptoks), -1))
                    h = h + attn_o
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
                else:
                    h = layer(
                        h,
                        mask="causal" if len(ptoks) > 1 else None,
                        cache=cc,
                    )

            p_stack = mx.stack(p_list, axis=0)
            u_stack = mx.stack(u_list, axis=0)
            s_exit_stack = mx.stack(s_exit_list, axis=0)
            c_stack = mx.stack(c_list, axis=0)
            mx.eval(p_stack, u_stack, s_exit_stack, c_stack)
            raw_page_gdn.append(
                (
                    doc_st,
                    doc_en,
                    cur_off,
                    p_stack,
                    u_stack,
                    s_exit_stack,
                    c_stack,
                )
            )
            cur_off += len(ptoks)

        first_k = mx.stack(
            [
                c_cur[i].keys[..., sys_len : sys_len + total_doc, :]
                for i in self.attn_indices
            ],
            axis=0,
        )
        first_v = mx.stack(
            [
                c_cur[i].values[..., sys_len : sys_len + total_doc, :]
                for i in self.attn_indices
            ],
            axis=0,
        )
        first_c = mx.stack([c_cur[i][0] for i in self.linear_indices], axis=0)
        mx.eval(first_k, first_v, first_c)

        compiled_pages = []
        for (
            doc_st,
            doc_en,
            orig_off,
            p_stack,
            u_stack,
            s_exit_stack,
            c_stack,
        ) in raw_page_gdn:
            k_view = first_k[:, :, :, doc_st:doc_en, :]
            v_view = first_v[:, :, :, doc_st:doc_en, :]
            if self.gdn_storage == "dense":
                p_cast = p_stack.astype(self.operator_dtype)
                u_cast = u_stack.astype(self.operator_dtype)
                mx.eval(p_cast, u_cast)
                compiled_pages.append(
                    CompiledHybridPage(
                        tokens=dtoks[doc_st:doc_en],
                        orig_offset=orig_off,
                        doc_tok_start=doc_st,
                        doc_tok_end=doc_en,
                        keys=k_view,
                        values=v_view,
                        gdn_P=p_cast,
                        gdn_U=u_cast,
                        conv_tail=c_stack,
                        compressed_gdn=None,
                    )
                )
            else:
                comp = CompressedGdnPage.from_dense(
                    s_exit_stack,
                    p_stack,
                    mode=self.gdn_storage,
                    rank=self.lowrank_r,
                    active_threshold=self.active_threshold,
                )
                compiled_pages.append(
                    CompiledHybridPage(
                        tokens=dtoks[doc_st:doc_en],
                        orig_offset=orig_off,
                        doc_tok_start=doc_st,
                        doc_tok_end=doc_en,
                        keys=k_view,
                        values=v_view,
                        gdn_P=None,
                        gdn_U=None,
                        conv_tail=c_stack,
                        compressed_gdn=comp,
                    )
                )

        if self.gdn_storage == "dense":
            first_s: mx.array | None = mx.stack(
                [c_cur[i][1] for i in self.linear_indices], axis=0
            ).astype(mx.float32)
            mx.eval(first_s)
        else:
            first_s = None

        p_seam_w = 0
        p_s_after_seam: mx.array | None = None
        p_tail_P: mx.array | None = None
        p_tail_U: mx.array | None = None
        p_tail_comp: CompressedGdnPage | None = None
        if self.passage_tail_seam is not None and total_doc > 0:
            p_seam_w = min(int(self.passage_tail_seam), total_doc)
            (
                p_s_after_seam,
                p_tail_P,
                p_tail_U,
                p_tail_comp,
            ) = self._extract_passage_tail_operator(dtoks, p_seam_w)

        return CompiledDocumentArtifact(
            doc_id=doc.doc_id,
            version=doc.version,
            capability=capability,
            tokens=dtoks,
            sys_len=sys_len,
            pages=tuple(compiled_pages),
            first_pos_keys=first_k,
            first_pos_values=first_v,
            first_pos_gdn_S=first_s,
            first_pos_conv=first_c,
            passage_seam_w=p_seam_w,
            passage_s_after_seam=p_s_after_seam,
            passage_tail_P=p_tail_P,
            passage_tail_U=p_tail_U,
            passage_tail_compressed=p_tail_comp,
        )

    def _extract_passage_tail_operator(
        self, dtoks: tuple[int, ...], seam_w: int
    ) -> tuple[mx.array, mx.array | None, mx.array | None, CompressedGdnPage | None]:
        """Extract exact passage-level HYPIC tail operator ``(P_tail, U_tail)`` over ``[seam_w : L]``
        and its single-state ``CompressedGdnPage`` compression (storing only ``U_tail`` + low-rank ``P_tail``).
        """
        total_doc = len(dtoks)
        sys_len = len(self.sys_tokens)
        c_t = _clone_cache_shallow(
            self._sys_cache, total_alloc=sys_len + total_doc + 8
        )
        w = min(seam_w, total_doc)
        if w > 0:
            self._run_model_chunked(dtoks[:w], c_t)
            mx.eval([c.state for c in c_t])
        s_after_seam = mx.stack(
            [c_t[i][1] for i in self.linear_indices], axis=0
        ).astype(mx.float32)

        if w >= total_doc:
            mx.eval(s_after_seam)
            return s_after_seam, None, None, None

        p_acc: mx.array | None = None
        u_acc: mx.array | None = None
        step = max(self.page_size, 64)
        for st in range(w, total_doc, step):
            en = min(st + step, total_doc)
            ptoks = dtoks[st:en]
            h = self.text_model.embed_tokens(mx.array(ptoks)[None])
            p_list: list[mx.array] = []
            u_list: list[mx.array] = []
            for idx, layer in enumerate(self.text_model.layers):
                cc = c_t[idx]
                if getattr(layer, "is_linear", False):
                    la = layer.linear_attn
                    normed = layer.input_layernorm(h)
                    qkv, z, b_g, a_g = _extract_gdn_qkvzab(la, normed)
                    conv_state = (
                        mx.zeros(
                            (1, la.conv_kernel_size - 1, la.conv_dim),
                            dtype=normed.dtype,
                        )
                        if cc[0] is None
                        else cc[0]
                    )
                    conv_in = mx.concatenate([conv_state, qkv], axis=1)
                    conv_tail = mx.contiguous(
                        conv_in[:, -(la.conv_kernel_size - 1) :, :]
                    )
                    conv_out = nn.silu(la.conv1d(conv_in))
                    q, k, v = [
                        t.reshape(1, len(ptoks), hh, dd)
                        for t, hh, dd in zip(
                            mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
                            [la.num_k_heads, la.num_k_heads, la.num_v_heads],
                            [la.head_k_dim, la.head_k_dim, la.head_v_dim],
                        )
                    ]
                    q, k = normalize_qk(q, k, inv_scale=la.head_k_dim**-0.5, eps=1e-6)
                    s_prev = (
                        mx.zeros(
                            (1, la.num_v_heads, la.head_v_dim, la.head_k_dim),
                            dtype=mx.float32,
                        )
                        if cc[1] is None
                        else cc[1].astype(mx.float32)
                    )
                    y_out, s_after = gated_delta_update(
                        q, k, v, a_g, b_g, la.A_log, la.dt_bias, s_prev
                    )
                    eye = mx.broadcast_to(
                        mx.eye(la.head_k_dim, dtype=mx.float32),
                        (1, la.num_v_heads, la.head_k_dim, la.head_k_dim),
                    )
                    _, p_mat = gated_delta_update(
                        q, k, mx.zeros_like(v), a_g, b_g, la.A_log, la.dt_bias, eye
                    )
                    u_mat = s_after.astype(mx.float32) - (
                        s_prev @ p_mat.astype(mx.float32)
                    )
                    cc[0] = conv_tail
                    cc[1] = s_after
                    if hasattr(cc, "advance"):
                        cc.advance(len(ptoks))
                    p_list.append(p_mat.astype(mx.float32))
                    u_list.append(u_mat.astype(mx.float32))
                    if hasattr(la, "norm"):
                        attn_o = la.out_proj(
                            la.norm(y_out, z).reshape(1, len(ptoks), -1)
                        )
                    else:
                        attn_o = la.out_proj(y_out.reshape(1, len(ptoks), -1))
                    h = h + attn_o
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
                else:
                    h = layer(
                        h,
                        mask="causal" if len(ptoks) > 1 else None,
                        cache=cc,
                    )
            p_chunk = mx.stack(p_list, axis=0)
            u_chunk = mx.stack(u_list, axis=0)
            if p_acc is None:
                p_acc, u_acc = p_chunk, u_chunk
            else:
                assert u_acc is not None
                p_acc = p_acc @ p_chunk
                u_acc = (u_acc @ p_chunk) + u_chunk
            mx.eval(p_acc, u_acc)

        assert p_acc is not None and u_acc is not None
        comp_tail = CompressedGdnPage.from_dense(
            u_acc,
            p_acc,
            mode="lowrank_int8",
            rank=self.lowrank_r,
            active_threshold=self.active_threshold,
        )
        p_cast = p_acc.astype(self.operator_dtype)
        u_cast = u_acc.astype(self.operator_dtype)
        mx.eval(s_after_seam, p_cast, u_cast)
        return s_after_seam, p_cast, u_cast, comp_tail

    def _select_from_page_scores(
        self,
        arts: Sequence[CompiledDocumentArtifact],
        scored_pages: list[tuple[float, int, int, str, int]],
    ) -> tuple[set[tuple[int, int]], list[tuple[str, int, float]]]:
        """Select relocated pages either via global ``refresh_ratio`` or per-doc count."""
        selected: set[tuple[int, int]] = set()
        ranked_log: list[tuple[str, int, float]] = []

        if self.refresh_ratio is not None:
            if self.refresh_ratio <= 0.0:
                return set(), []
            total_reloc = sum(arts[d].num_tokens for d in range(1, len(arts)))
            budget_toks = round(self.refresh_ratio * total_reloc)
            if budget_toks <= 0:
                return set(), []
            scored_sorted = sorted(scored_pages, key=lambda x: x[0], reverse=True)
            acc_toks = 0
            for score, d_idx, p_idx, doc_id, p_toks in scored_sorted:
                if acc_toks >= budget_toks and len(selected) > 0:
                    break
                selected.add((d_idx, p_idx))
                ranked_log.append((doc_id, p_idx, round(score, 5)))
                acc_toks += p_toks
            return selected, ranked_log

        if self.select_pages_per_doc <= 0:
            return set(), []
        by_doc: dict[int, list[tuple[float, int, str]]] = {}
        for score, d_idx, p_idx, doc_id, _ in scored_pages:
            by_doc.setdefault(d_idx, []).append((score, p_idx, doc_id))
        for d_idx, items in by_doc.items():
            items.sort(reverse=True)
            for score, p_idx, doc_id in items[: self.select_pages_per_doc]:
                selected.add((d_idx, p_idx))
                ranked_log.append((doc_id, p_idx, round(score, 5)))
        ranked_log.sort(key=lambda x: x[2], reverse=True)
        return selected, ranked_log

    def _select_pages_at_first_attn(
        self,
        arts: Sequence[CompiledDocumentArtifact],
        q_toks: Sequence[int],
        *,
        use_propagator: bool = True,
    ) -> tuple[set[tuple[int, int]], list[tuple[str, int, float]]]:
        """Score relocated pages using query-to-key attention at ``routing_attn_idx``."""
        if len(arts) <= 1 or not q_toks:
            return set(), []
        if self.refresh_ratio is not None and self.refresh_ratio <= 0.0:
            return set(), []
        if self.refresh_ratio is None and self.select_pages_per_doc <= 0:
            return set(), []

        r_pos = self.routing_attn_pos
        r_idx = self.routing_attn_idx

        k_route_parts = [
            self._sys_keys[r_pos],
            arts[0].first_pos_keys[r_pos],
        ]
        cur_pos = len(self.sys_tokens) + arts[0].num_tokens
        page_spans: list[tuple[int, str, int, int, int, int]] = []

        if self.has_linear:
            assert self._sys_gdn_S is not None and arts[0].first_pos_conv is not None
            n_early_lin = sum(1 for i in self.linear_indices if i < r_idx)
            s_early = self._doc_terminal_gdn(arts[0])[:n_early_lin]
            c_early = arts[0].first_pos_conv[:n_early_lin]

            for d_idx in range(1, len(arts)):
                art = arts[d_idx]
                s_prev_tilde = self._sys_gdn_S[:n_early_lin]
                for p_idx, page in enumerate(art.pages):
                    if n_early_lin > 0:
                        s_early, s_prev_tilde = advance_page_gdn(
                            s_early,
                            page,
                            s_prev_tilde,
                            use_propagator=use_propagator,
                            n_layers=n_early_lin,
                        )
                        assert page.conv_tail is not None
                        c_early = page.conv_tail[:n_early_lin]
                    page_spans.append(
                        (
                            d_idx,
                            art.doc_id,
                            p_idx,
                            cur_pos,
                            cur_pos + page.num_tokens,
                            page.num_tokens,
                        )
                    )
                    cur_pos += page.num_tokens
                delta_doc = (cur_pos - art.num_tokens) - len(self.sys_tokens)
                k_route_parts.append(
                    rope_shift_keys(
                        art.first_pos_keys[r_pos],
                        rotary_dim=self.rotary_dim,
                        rope_theta=self.rope_theta,
                        delta_pos=delta_doc,
                    )
                )

            hq = self.text_model.embed_tokens(mx.array(q_toks)[None])
            for lin_pos in range(n_early_lin):
                layer_idx = self.linear_indices[lin_pos]
                ac = ArraysCache(size=2)
                ac[0] = c_early[lin_pos]
                ac[1] = s_early[lin_pos]
                hq = self.text_model.layers[layer_idx](hq, mask=None, cache=ac)
        else:
            # Pure-Transformer control: build RoPE-shifted early-layer KV (0..r_pos) and run q_toks
            early_k_lists: list[list[mx.array]] = [
                [self._sys_keys[ap], arts[0].first_pos_keys[ap]]
                for ap in range(r_pos + 1)
            ]
            early_v_lists: list[list[mx.array]] = [
                [self._sys_values[ap], arts[0].first_pos_values[ap]]
                for ap in range(r_pos + 1)
            ]
            for d_idx in range(1, len(arts)):
                art = arts[d_idx]
                delta_doc = cur_pos - len(self.sys_tokens)
                shifted_early = rope_shift_keys(
                    art.first_pos_keys[: r_pos + 1],
                    rotary_dim=self.rotary_dim,
                    rope_theta=self.rope_theta,
                    delta_pos=delta_doc,
                )
                for ap in range(r_pos + 1):
                    early_k_lists[ap].append(shifted_early[ap])
                    early_v_lists[ap].append(art.first_pos_values[ap])
                for p_idx, page in enumerate(art.pages):
                    page_spans.append(
                        (
                            d_idx,
                            art.doc_id,
                            p_idx,
                            cur_pos,
                            cur_pos + page.num_tokens,
                            page.num_tokens,
                        )
                    )
                    cur_pos += page.num_tokens
            k_route_parts = early_k_lists[r_pos]
            hq = self.text_model.embed_tokens(mx.array(q_toks)[None])
            for ap in range(r_pos):
                layer_idx = self.attn_indices[ap]
                kv_e = KVCache()
                k_cat_e = mx.concatenate(early_k_lists[ap], axis=2)
                v_cat_e = mx.concatenate(early_v_lists[ap], axis=2)
                total_e = cur_pos + len(q_toks) + 4
                _, nh, _, dh = k_cat_e.shape
                kv_e.keys = mx.zeros((1, nh, total_e, dh), dtype=k_cat_e.dtype)
                kv_e.values = mx.zeros((1, nh, total_e, dh), dtype=v_cat_e.dtype)
                kv_e.keys[..., :cur_pos, :] = k_cat_e
                kv_e.values[..., :cur_pos, :] = v_cat_e
                kv_e.offset = cur_pos
                hq = self.text_model.layers[layer_idx](
                    hq,
                    mask="causal" if len(q_toks) > 1 else None,
                    cache=kv_e,
                )

        fa_layer = self.text_model.layers[r_idx]
        fa = fa_layer.self_attn
        qq, _ = _project_q_and_k(fa_layer, hq, offset=cur_pos)

        k_all = mx.concatenate(k_route_parts, axis=2)
        n_h_fa, n_kv_fa = _attn_head_counts(fa)
        rep = n_h_fa // n_kv_fa
        if rep > 1:
            k_all = mx.repeat(k_all, rep, axis=1)
        scores = (
            qq.astype(mx.float32) @ k_all.astype(mx.float32).transpose(0, 1, 3, 2)
        ) * fa.scale
        probs = mx.softmax(scores, axis=-1)
        tok_mass = mx.mean(probs, axis=(0, 1, 2))
        mx.eval(tok_mass)

        scored_pages: list[tuple[float, int, int, str, int]] = []
        for d_idx, doc_id, p_idx, st, en, p_toks in page_spans:
            mass = float(mx.sum(tok_mass[st:en]).item())
            scored_pages.append((mass, d_idx, p_idx, doc_id, p_toks))
        return self._select_from_page_scores(arts, scored_pages)

    def _select_pages_cacheblend_deviation(
        self,
        arts: Sequence[CompiledDocumentArtifact],
    ) -> tuple[set[tuple[int, int]], list[tuple[str, int, float]]]:
        """CacheBlend-style early-layer KV deviation page selection (Yao et al., EuroSys 2025).

        Runs layers ``0 .. cacheblend_attn_idx - 1`` live across relocated documents starting
        from ``sys + d_0``'s exact prefix state, projects live keys at ``cacheblend_attn_idx``,
        and selects relocated pages with the highest mean L2 key deviation from RoPE-shifted cache.
        """
        if len(arts) <= 1:
            return set(), []
        if self.refresh_ratio is not None and self.refresh_ratio <= 0.0:
            return set(), []
        if self.refresh_ratio is None and self.select_pages_per_doc <= 0:
            return set(), []

        cb_pos = self.cacheblend_attn_pos
        cb_idx = self.cacheblend_attn_idx
        reloc_start = len(self.sys_tokens) + arts[0].num_tokens
        reloc_toks: list[int] = []
        k_cached_parts: list[mx.array] = []
        page_rel_spans: list[tuple[int, str, int, int, int, int]] = []

        cur_rel = 0
        for d_idx in range(1, len(arts)):
            art = arts[d_idx]
            reloc_toks.extend(art.tokens)
            delta_doc = (reloc_start + cur_rel) - len(self.sys_tokens)
            k_cached_parts.append(
                rope_shift_keys(
                    art.first_pos_keys[cb_pos],
                    rotary_dim=self.rotary_dim,
                    rope_theta=self.rope_theta,
                    delta_pos=delta_doc,
                )
            )
            for p_idx, page in enumerate(art.pages):
                page_rel_spans.append(
                    (
                        d_idx,
                        art.doc_id,
                        p_idx,
                        cur_rel,
                        cur_rel + page.num_tokens,
                        page.num_tokens,
                    )
                )
                cur_rel += page.num_tokens

        if not reloc_toks:
            return set(), []

        # Run layers 0 .. cb_idx - 1 live across reloc_toks
        step = max(self.prefill_step_size, 64)
        k_live_chunks: list[mx.array] = []

        if self.has_linear:
            assert arts[0].first_pos_conv is not None
            n_early_lin = sum(1 for i in self.linear_indices if i < cb_idx)
            s_init = self._doc_terminal_gdn(arts[0])[:n_early_lin]
            c_init = arts[0].first_pos_conv[:n_early_lin]
            early_caches = []
            for lp in range(n_early_lin):
                ac = ArraysCache(size=2)
                ac[0] = c_init[lp]
                ac[1] = s_init[lp]
                early_caches.append(ac)

            for st in range(0, len(reloc_toks), step):
                ch = reloc_toks[st : st + step]
                h = self.text_model.embed_tokens(mx.array(ch)[None])
                for lp in range(n_early_lin):
                    layer_idx = self.linear_indices[lp]
                    h = self.text_model.layers[layer_idx](
                        h, mask=None, cache=early_caches[lp]
                    )
                _, kk = _project_q_and_k(
                    self.text_model.layers[cb_idx], h, offset=reloc_start + st
                )
                k_live_chunks.append(kk)
        else:
            # Pure Transformer: cb_idx == 1 -> run Layer 0 live with sys + d0 KV prefix
            early_kvs: list[KVCache] = []
            total_cap = reloc_start + len(reloc_toks) + 8
            for ap in range(cb_pos):
                kv_e = KVCache()
                _, nh, _, dh = self._sys_keys[ap].shape
                kv_e.keys = mx.zeros((1, nh, total_cap, dh), dtype=self._sys_keys.dtype)
                kv_e.values = mx.zeros(
                    (1, nh, total_cap, dh), dtype=self._sys_values.dtype
                )
                s_len = len(self.sys_tokens)
                kv_e.keys[..., :s_len, :] = self._sys_keys[ap]
                kv_e.values[..., :s_len, :] = self._sys_values[ap]
                kv_e.keys[..., s_len:reloc_start, :] = arts[0].first_pos_keys[ap]
                kv_e.values[..., s_len:reloc_start, :] = arts[0].first_pos_values[ap]
                kv_e.offset = reloc_start
                early_kvs.append(kv_e)

            for st in range(0, len(reloc_toks), step):
                ch = reloc_toks[st : st + step]
                h = self.text_model.embed_tokens(mx.array(ch)[None])
                for ap in range(cb_pos):
                    layer_idx = self.attn_indices[ap]
                    h = self.text_model.layers[layer_idx](
                        h,
                        mask="causal" if len(ch) > 1 else None,
                        cache=early_kvs[ap],
                    )
                _, kk = _project_q_and_k(
                    self.text_model.layers[cb_idx], h, offset=reloc_start + st
                )
                k_live_chunks.append(kk)

        k_live = (
            k_live_chunks[0]
            if len(k_live_chunks) == 1
            else mx.concatenate(k_live_chunks, axis=2)
        ).astype(mx.float32)
        k_cached = mx.concatenate(k_cached_parts, axis=2).astype(mx.float32)
        tok_dev = mx.mean(mx.linalg.norm(k_live - k_cached, axis=-1), axis=(0, 1))
        mx.eval(tok_dev)

        scored_pages: list[tuple[float, int, int, str, int]] = []
        for d_idx, doc_id, p_idx, st, en, p_toks in page_rel_spans:
            dev_mean = float(mx.mean(tok_dev[st:en]).item())
            scored_pages.append((dev_mean, d_idx, p_idx, doc_id, p_toks))
        return self._select_from_page_scores(arts, scored_pages)

    def _init_preallocated_work_cache(
        self,
        art0: CompiledDocumentArtifact,
        total_alloc: int,
    ) -> tuple[list[Any], dict[int, int], dict[int, int]]:
        """Allocate one in-place prompt cache seeded with ``sys + d_0`` (zero reallocations)."""
        lin_map = {idx: pos for pos, idx in enumerate(self.linear_indices)}
        attn_map = {idx: pos for pos, idx in enumerate(self.attn_indices)}
        sys_len = len(self.sys_tokens)
        off0 = sys_len + art0.num_tokens
        gdn0 = self._doc_terminal_gdn(art0) if self.has_linear else None
        conv0 = art0.first_pos_conv

        cache_out: list[Any] = []
        for idx in range(len(self.text_model.layers)):
            if idx in lin_map:
                assert gdn0 is not None and conv0 is not None
                lp = lin_map[idx]
                ac = ArraysCache(size=2)
                ac[0] = conv0[lp]
                ac[1] = gdn0[lp]
                cache_out.append(ac)
            else:
                ap = attn_map[idx]
                kv = KVCache()
                _, n_h, _, d_h = art0.first_pos_keys[ap].shape
                kv_dt = art0.first_pos_keys.dtype
                kv.keys = mx.zeros((1, n_h, total_alloc, d_h), dtype=kv_dt)
                kv.values = mx.zeros((1, n_h, total_alloc, d_h), dtype=kv_dt)
                if sys_len > 0:
                    kv.keys[..., :sys_len, :] = self._sys_keys[ap]
                    kv.values[..., :sys_len, :] = self._sys_values[ap]
                if art0.num_tokens > 0:
                    kv.keys[..., sys_len:off0, :] = art0.first_pos_keys[ap]
                    kv.values[..., sys_len:off0, :] = art0.first_pos_values[ap]
                kv.offset = off0
                cache_out.append(kv)
        return cache_out, lin_map, attn_map

    def _caches_from_evaluated_stacks(
        self,
        k_cat: mx.array,
        v_cat: mx.array,
        gdn_S: mx.array | None,
        conv_S: mx.array | None,
        total_offset: int,
        extra_tokens: int = 256,
    ) -> list[Any]:
        lin_map = {idx: pos for pos, idx in enumerate(self.linear_indices)}
        attn_map = {idx: pos for pos, idx in enumerate(self.attn_indices)}
        cap = total_offset + extra_tokens
        cache_out: list[Any] = []
        for idx in range(len(self.text_model.layers)):
            if idx in lin_map:
                assert gdn_S is not None and conv_S is not None
                lp = lin_map[idx]
                ac = ArraysCache(size=2)
                ac[0] = conv_S[lp]
                ac[1] = gdn_S[lp]
                cache_out.append(ac)
            else:
                ap = attn_map[idx]
                kv = KVCache()
                _, n_h, _, d_h = k_cat[ap].shape
                kv.keys = mx.zeros((1, n_h, cap, d_h), dtype=k_cat.dtype)
                kv.values = mx.zeros((1, n_h, cap, d_h), dtype=v_cat.dtype)
                kv.keys[..., :total_offset, :] = k_cat[ap, ..., :total_offset, :]
                kv.values[..., :total_offset, :] = v_cat[ap, ..., :total_offset, :]
                kv.offset = total_offset
                cache_out.append(kv)
        return cache_out

    def _write_shifted_doc_slice_inplace(
        self,
        c_work: list[Any],
        art: CompiledDocumentArtifact,
        doc_st: int,
        doc_en: int,
        cur_pos: int,
    ) -> int:
        span_len = doc_en - doc_st
        if span_len <= 0:
            return cur_pos
        orig_off = len(self.sys_tokens) + doc_st
        delta = cur_pos - orig_off
        k_sub = rope_shift_keys(
            art.first_pos_keys[:, :, :, doc_st:doc_en, :],
            rotary_dim=self.rotary_dim,
            rope_theta=self.rope_theta,
            delta_pos=delta,
        )
        v_sub = art.first_pos_values[:, :, :, doc_st:doc_en, :]
        new_pos = cur_pos + span_len
        for ap, layer_idx in enumerate(self.attn_indices):
            kv: KVCache = c_work[layer_idx]
            assert kv.keys is not None and kv.values is not None
            kv.keys[..., cur_pos:new_pos, :] = k_sub[ap]
            kv.values[..., cur_pos:new_pos, :] = v_sub[ap]
            kv.offset = new_pos
        return new_pos

    def _set_gdn_on_work_cache(
        self, c_work: list[Any], gdn_S: mx.array, conv_S: mx.array
    ) -> None:
        for lp, layer_idx in enumerate(self.linear_indices):
            c_work[layer_idx][0] = conv_S[lp]
            c_work[layer_idx][1] = gdn_S[lp]

    def _get_gdn_from_work_cache(self, c_work: list[Any]) -> tuple[mx.array, mx.array]:
        g_s = mx.stack([c_work[i][1] for i in self.linear_indices], axis=0).astype(
            mx.float32
        )
        c_s = mx.stack([c_work[i][0] for i in self.linear_indices], axis=0)
        return g_s, c_s

    def _query_cacheblend_token_pure(
        self,
        arts: Sequence[CompiledDocumentArtifact],
        q_toks: Sequence[int],
        *,
        t_start: float,
        max_tokens: int,
        return_logits: bool,
    ) -> QueryOutcome:
        """Exact sparse token-level CacheBlend (Yao et al., EuroSys 2025) for pure Transformers.

        Runs Layer 0 exact across relocated chunks (using cached position-exact Layer-0 KV),
        ranks individual relocated tokens by Layer-1 L2 key deviation, and recomputes only
        the top ``refresh_ratio`` tokens sparsely across Layers ``1 .. L-1`` in-place.
        """
        if self.has_linear:
            raise ValueError(
                "Token-level sparse CacheBlend requires a pure-attention Transformer; "
                "hybrid recurrent layers cannot skip isolated non-contiguous tokens."
            )
        doc_tok_total = sum(a.num_tokens for a in arts)
        sys_len = len(self.sys_tokens)
        off0 = sys_len + arts[0].num_tokens
        total_ctx = sys_len + doc_tok_total
        total_alloc = total_ctx + len(q_toks) + max_tokens + 16

        c_work, _, _ = self._init_preallocated_work_cache(arts[0], total_alloc)
        cur_pos = off0
        reloc_toks: list[int] = []
        for d_idx in range(1, len(arts)):
            art = arts[d_idx]
            reloc_toks.extend(art.tokens)
            cur_pos = self._write_shifted_doc_slice_inplace(
                c_work, art, 0, art.num_tokens, cur_pos
            )

        n_reloc = len(reloc_toks)
        ratio = self.refresh_ratio if self.refresh_ratio is not None else 0.15
        m_sel = 0

        if n_reloc > 0 and ratio > 0.0:
            # 1. Chunked Layer-0 pass over reloc_toks attending to exact Layer-0 KV
            kv0 = KVCache()
            _, nh_kv0, _, dh0 = self._sys_keys[0].shape
            kv0.keys = mx.zeros(
                (1, nh_kv0, total_ctx + 8, dh0), dtype=self._sys_keys.dtype
            )
            kv0.values = mx.zeros(
                (1, nh_kv0, total_ctx + 8, dh0), dtype=self._sys_values.dtype
            )
            if sys_len > 0:
                kv0.keys[..., :sys_len, :] = self._sys_keys[0]
                kv0.values[..., :sys_len, :] = self._sys_values[0]
            if arts[0].num_tokens > 0:
                kv0.keys[..., sys_len:off0, :] = arts[0].first_pos_keys[0]
                kv0.values[..., sys_len:off0, :] = arts[0].first_pos_values[0]
            kv0.offset = off0

            step = max(self.prefill_step_size, 64)
            h1_chunks: list[mx.array] = []
            k1_chunks: list[mx.array] = []
            layer0 = self.text_model.layers[0]
            layer1 = self.text_model.layers[1]
            for st in range(0, n_reloc, step):
                ch = reloc_toks[st : st + step]
                h = self.text_model.embed_tokens(mx.array(ch)[None])
                h = layer0(h, mask="causal" if len(ch) > 1 else None, cache=kv0)
                h1_chunks.append(h)
                _, kk1 = _project_q_and_k(layer1, h, offset=off0 + st)
                k1_chunks.append(kk1)

            h1_all = (
                h1_chunks[0]
                if len(h1_chunks) == 1
                else mx.concatenate(h1_chunks, axis=1)
            )
            k1_live = (
                k1_chunks[0]
                if len(k1_chunks) == 1
                else mx.concatenate(k1_chunks, axis=2)
            ).astype(mx.float32)
            k1_cached = c_work[1].keys[..., off0:total_ctx, :].astype(mx.float32)
            dev = mx.mean(mx.linalg.norm(k1_live - k1_cached, axis=-1), axis=(0, 1))
            mx.eval(dev)
            dev_np = np.array(dev)

            m_sel = max(1, min(n_reloc, round(ratio * n_reloc)))
            sel_rel = np.sort(np.argpartition(dev_np, -m_sel)[-m_sel:])
            sel_rel_mx = mx.array(sel_rel.tolist())
            sel_abs_mx = mx.array((sel_rel + off0).tolist())

            h_sel = h1_all[:, sel_rel_mx, :]
            half = self.rotary_dim // 2
            freq_seq = mx.arange(0, half, dtype=mx.float32) / float(half)
            inv_freq = float(self.rope_theta) ** (-freq_seq)
            angles = sel_abs_mx.astype(mx.float32)[:, None] * inv_freq[None, :]
            cos_s = mx.cos(angles)[None, None, :, :]
            sin_s = mx.sin(angles)[None, None, :, :]

            def _apply_sparse_rope(x: mx.array) -> mx.array:
                orig_dt = x.dtype
                xr = x[..., : self.rotary_dim].astype(mx.float32)
                xp = x[..., self.rotary_dim :]
                x1, x2 = xr[..., :half], xr[..., half:]
                rot = mx.concatenate(
                    [x1 * cos_s - x2 * sin_s, x2 * cos_s + x1 * sin_s], axis=-1
                ).astype(orig_dt)
                return mx.concatenate([rot, xp], axis=-1) if xp.shape[-1] > 0 else rot

            k_pos_all = mx.arange(0, total_ctx)[None, :]
            mask_sel = (k_pos_all <= sel_abs_mx[:, None])[None, None, :, :]

            for l_idx in range(1, len(self.text_model.layers)):
                lyr = self.text_model.layers[l_idx]
                fa = lyr.self_attn
                nh, nkv = _attn_head_counts(fa)
                norm_s = lyr.input_layernorm(h_sel)
                ks_raw = fa.k_proj(norm_s).reshape(1, m_sel, nkv, -1)
                head_dim = ks_raw.shape[-1]
                q_raw = fa.q_proj(norm_s)
                if q_raw.shape[-1] == 2 * nh * head_dim:
                    qs_raw, q_gate = mx.split(
                        q_raw.reshape(1, m_sel, nh, -1), 2, axis=-1
                    )
                else:
                    qs_raw = q_raw.reshape(1, m_sel, nh, -1)
                    q_gate = None
                vs = fa.v_proj(norm_s).reshape(1, m_sel, nkv, -1).transpose(0, 2, 1, 3)
                if hasattr(fa, "q_norm") and fa.q_norm is not None:
                    qs_raw = fa.q_norm(qs_raw)
                if hasattr(fa, "k_norm") and fa.k_norm is not None:
                    ks_raw = fa.k_norm(ks_raw)
                qs = _apply_sparse_rope(qs_raw.transpose(0, 2, 1, 3))
                ks = _apply_sparse_rope(ks_raw.transpose(0, 2, 1, 3))

                c_work[l_idx].keys[..., sel_abs_mx, :] = ks
                c_work[l_idx].values[..., sel_abs_mx, :] = vs
                k_full = c_work[l_idx].keys[..., :total_ctx, :]
                v_full = c_work[l_idx].values[..., :total_ctx, :]
                attn_s = mx.fast.scaled_dot_product_attention(
                    qs, k_full, v_full, scale=fa.scale, mask=mask_sel
                ).transpose(0, 2, 1, 3)
                if q_gate is not None:
                    attn_s = attn_s * mx.sigmoid(q_gate)
                os_out = fa.o_proj(attn_s.reshape(1, m_sel, -1))
                h_sel = h_sel + os_out
                h_sel = h_sel + lyr.mlp(lyr.post_attention_layernorm(h_sel))

        logits = self._run_model_chunked(q_toks, c_work)[:, -1:, :]
        mx.eval(logits)
        ttft_ms = (time.perf_counter() - t_start) * 1000.0
        fastforwarded = doc_tok_total - m_sel
        self.stats.live_prefilled_doc_tokens += m_sel
        self.stats.fastforwarded_doc_tokens += fastforwarded
        self.stats.query_prefilled_tokens += len(q_toks)
        ans, ids = self._greedy_decode_from_logits(logits, c_work, max_tokens)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return QueryOutcome(
            answer_text=ans,
            output_token_ids=ids,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            doc_tokens_total=doc_tok_total,
            doc_tokens_recomputed=m_sel,
            doc_tokens_fastforwarded=fastforwarded,
            source="tier1_linked",
            selected_pages=[],
            final_logits=logits if return_logits else None,
        )

    def query(
        self,
        principal: str,
        doc_ids: Sequence[str],
        query_suffix: str,
        *,
        mode: LinkMode = "full",
        max_tokens: int = 128,
        return_logits: bool = False,
        fixed_selected_pages: set[tuple[int, int]] | None = None,
    ) -> QueryOutcome:
        self.stats.total_queries += 1
        t_start = time.perf_counter()

        # 1. Constant-shape pre-cache authorization gate (0 cache lookups on failure)
        metas = [
            (d.doc_id, d.version, d.sha256_hex)
            if (d := self._docs.get(did)) is not None
            else None
            for did in doc_ids
        ]
        try:
            doc_caps = self.authorizer.authorize_and_mint(principal, metas, doc_ids)
        except Exception:
            self.stats.refused_queries += 1
            raise

        q_toks = self.tokenizer.encode(query_suffix, add_special_tokens=False)

        # 2. Fetch or compile Tier-1 single-document artifacts
        arts: list[CompiledDocumentArtifact] = []
        for did, cap in zip(doc_ids, doc_caps):
            art = self._tier1.get(cap)
            if art is None:
                self.stats.tier1_doc_compiles += 1
                art = self._compile_document(self._docs[did], cap)
                self._tier1[cap] = art
            else:
                self.stats.tier1_doc_hits += 1
            arts.append(art)

        doc_tok_total = sum(a.num_tokens for a in arts)
        selected_set: set[tuple[int, int]] = set()
        selected_log: list[tuple[str, int, float]] = []
        use_prop = True

        if mode == "cacheblend_token":
            return self._query_cacheblend_token_pure(
                arts,
                q_toks,
                t_start=t_start,
                max_tokens=max_tokens,
                return_logits=return_logits,
            )

        if len(arts) > 1:
            if fixed_selected_pages is not None and mode in (
                "full",
                "no_gdn_prop",
                "cacheblend",
                "cacheblend_no_gdn",
            ):
                selected_set = set(fixed_selected_pages)
                use_prop = mode in ("full", "cacheblend")
            elif mode == "zero":
                selected_set = set()
                use_prop = True
            elif mode == "no_gdn_prop":
                selected_set, selected_log = self._select_pages_at_first_attn(
                    arts, q_toks, use_propagator=False
                )
                use_prop = False
            elif mode == "full":
                selected_set, selected_log = self._select_pages_at_first_attn(
                    arts, q_toks, use_propagator=True
                )
                use_prop = True
            elif mode == "cacheblend":
                selected_set, selected_log = self._select_pages_cacheblend_deviation(
                    arts
                )
                use_prop = True
            elif mode == "cacheblend_no_gdn":
                selected_set, selected_log = self._select_pages_cacheblend_deviation(
                    arts
                )
                use_prop = False
            elif mode in (
                "boundary",
                "hypic_dense",
                "hypic_lowrank",
                "linearkv_zero",
                "linearkv_seam",
                "causal_reset_gdn",
                "causal_block_attn",
            ):
                selected_set = set()
                use_prop = mode not in ("linearkv_zero", "linearkv_seam")
            else:
                raise ValueError(f"Unknown LinkMode: {mode!r}")

        # 3. Tier-2 lookup keyed by BOTH meet capability AND exact page selection mask
        # (fixes cross-query Tier-2 contamination when different queries select different pages!)
        sel_sig = ",".join(f"{d}:{p}" for d, p in sorted(selected_set))
        meet_cap = f"{mode}|{self.authorizer.meet_capability(doc_caps)}|sel={sel_sig}"
        if self.enable_tier2 and len(arts) > 1 and meet_cap in self._tier2:
            self.stats.tier2_meet_hits += 1
            self._tier2.move_to_end(meet_cap)
            _, doc_tok_total, (k_c, v_c, g_c, c_c, c_off) = self._tier2[meet_cap]
            c_work = self._caches_from_evaluated_stacks(
                k_c,
                v_c,
                g_c,
                c_c,
                c_off,
                extra_tokens=len(q_toks) + max_tokens + 16,
            )
            self.stats.fastforwarded_doc_tokens += doc_tok_total
            logits = self._run_model_chunked(q_toks, c_work)[:, -1:, :]
            mx.eval(logits)
            ttft_ms = (time.perf_counter() - t_start) * 1000.0
            self.stats.query_prefilled_tokens += len(q_toks)
            ans, ids = self._greedy_decode_from_logits(logits, c_work, max_tokens)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return QueryOutcome(
                answer_text=ans,
                output_token_ids=ids,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                doc_tokens_total=doc_tok_total,
                doc_tokens_recomputed=0,
                doc_tokens_fastforwarded=doc_tok_total,
                source="tier2_meet",
                selected_pages=selected_log,
                final_logits=logits if return_logits else None,
            )

        # 4. Pre-allocated in-place linking (zero prefix reallocations!)
        total_alloc = (
            len(self.sys_tokens) + doc_tok_total + len(q_toks) + max_tokens + 16
        )
        c_work, _, _ = self._init_preallocated_work_cache(arts[0], total_alloc)
        cur_pos = len(self.sys_tokens) + arts[0].num_tokens
        recomputed = 0

        if self.has_linear:
            gdn_S, conv_S = self._get_gdn_from_work_cache(c_work)
        else:
            gdn_S = None
            conv_S = None

        if len(arts) > 1:
            if mode in ("hypic_dense", "hypic_lowrank", "linearkv_zero", "linearkv_seam"):
                # Faithful HYPIC (live seam [0:w] -> excluded tail operator [w:L] starting from S_live(w))
                # and faithful LinearKV (single cached passage exit state, zero operator transport).
                for d_idx in range(1, len(arts)):
                    art = arts[d_idx]
                    w = 0 if mode == "linearkv_zero" else min(
                        art.passage_seam_w if (mode in ("hypic_dense", "hypic_lowrank") and art.passage_seam_w > 0) else self.boundary_tokens,
                        art.num_tokens,
                    )
                    if w >= art.num_tokens:
                        self._run_model_chunked(art.tokens, c_work)
                        cur_pos += art.num_tokens
                        recomputed += art.num_tokens
                        if self.has_linear:
                            gdn_S, conv_S = self._get_gdn_from_work_cache(c_work)
                        continue
                    if w > 0:
                        self._run_model_chunked(art.tokens[:w], c_work)
                        cur_pos += w
                        recomputed += w
                    if self.has_linear:
                        s_live_w, _ = self._get_gdn_from_work_cache(c_work)
                    else:
                        s_live_w = None
                    cur_pos = self._write_shifted_doc_slice_inplace(
                        c_work, art, w, art.num_tokens, cur_pos
                    )
                    if self.has_linear:
                        assert s_live_w is not None and art.first_pos_conv is not None
                        if mode == "hypic_dense":
                            if art.passage_tail_P is None or art.passage_tail_U is None:
                                raise ValueError(
                                    "hypic_dense requires engine initialized with passage_tail_seam >= 0"
                                )
                            gdn_S = (
                                s_live_w @ art.passage_tail_P.astype(mx.float32)
                            ) + art.passage_tail_U.astype(mx.float32)
                        elif mode == "hypic_lowrank":
                            if art.passage_tail_compressed is None:
                                raise ValueError(
                                    "hypic_lowrank requires engine initialized with passage_tail_seam >= 0"
                                )
                            gdn_S, _ = art.passage_tail_compressed.apply(
                                s_live_w,
                                mx.zeros_like(s_live_w),
                                use_propagator=True,
                            )
                        else:  # linearkv_zero / linearkv_seam
                            gdn_S = self._doc_terminal_gdn(art)
                        conv_S = art.first_pos_conv
                        self._set_gdn_on_work_cache(c_work, gdn_S, conv_S)
            elif mode in ("causal_reset_gdn", "causal_block_attn"):
                # Within-model causal attribution on Full-Prefill
                sys_len_c = len(self.sys_tokens)
                for d_idx in range(1, len(arts)):
                    art = arts[d_idx]
                    if mode == "causal_reset_gdn":
                        if self.has_linear:
                            assert self._sys_gdn_S is not None and self._sys_conv is not None
                            gdn_S, conv_S = self._sys_gdn_S, self._sys_conv
                            self._set_gdn_on_work_cache(c_work, gdn_S, conv_S)
                        self._run_model_chunked(art.tokens, c_work)
                        cur_pos += art.num_tokens
                        recomputed += art.num_tokens
                        if self.has_linear:
                            gdn_S, conv_S = self._get_gdn_from_work_cache(c_work)
                    else:  # causal_block_attn
                        doc_start = cur_pos
                        step = max(self.prefill_step_size, 64)
                        for st in range(0, art.num_tokens, step):
                            ch = art.tokens[st : st + step]
                            ch_len = len(ch)
                            total_k = cur_pos + ch_len
                            q_pos = mx.arange(cur_pos, cur_pos + ch_len)[:, None]
                            k_pos = mx.arange(0, total_k)[None, :]
                            bool_mask = ((k_pos <= q_pos) & ((k_pos < sys_len_c) | (k_pos >= doc_start)))[
                                None, None, :, :
                            ]
                            h = self.text_model.embed_tokens(mx.array(ch)[None])
                            for idx, layer in enumerate(self.text_model.layers):
                                if getattr(layer, "is_linear", False):
                                    h = layer(h, mask=None, cache=c_work[idx])
                                else:
                                    h = layer(h, mask=bool_mask, cache=c_work[idx])
                            cur_pos += ch_len
                            recomputed += ch_len
                        if self.has_linear:
                            gdn_S, conv_S = self._get_gdn_from_work_cache(c_work)
            elif mode == "boundary":
                # EPIC-style leading boundary_tokens KV refresh (legacy per-page transport;
                # use mode="hypic_dense"/"hypic_lowrank" for faithful excluded-seam HYPIC).
                b_tok = self.boundary_tokens
                for d_idx in range(1, len(arts)):
                    art = arts[d_idx]
                    head_n = min(b_tok, art.num_tokens)
                    if head_n >= art.num_tokens or len(art.pages) < 1:
                        self._run_model_chunked(art.tokens, c_work)
                        cur_pos += art.num_tokens
                        recomputed += art.num_tokens
                        if self.has_linear:
                            gdn_S, conv_S = self._get_gdn_from_work_cache(c_work)
                    else:
                        s_before_doc = gdn_S
                        if head_n > 0:
                            self._run_model_chunked(art.tokens[:head_n], c_work)
                            cur_pos += head_n
                            recomputed += head_n
                        cur_pos = self._write_shifted_doc_slice_inplace(
                            c_work, art, head_n, art.num_tokens, cur_pos
                        )
                        if self.has_linear:
                            assert (
                                s_before_doc is not None and self._sys_gdn_S is not None
                            )
                            s_cur = s_before_doc
                            s_prev_tilde = self._sys_gdn_S
                            for page in art.pages:
                                s_cur, s_prev_tilde = advance_page_gdn(
                                    s_cur,
                                    page,
                                    s_prev_tilde,
                                    use_propagator=use_prop,
                                )
                            assert art.pages[-1].conv_tail is not None
                            gdn_S = s_cur
                            conv_S = art.pages[-1].conv_tail
                            self._set_gdn_on_work_cache(c_work, gdn_S, conv_S)
            else:
                for d_idx in range(1, len(arts)):
                    art = arts[d_idx]
                    pages = art.pages
                    # Precompute compilation entry & exit states once (eliminates double int8 dequantization)
                    s_entry_list: list[mx.array] = []
                    s_exit_deq_list: list[mx.array | None] = []
                    if self.has_linear:
                        assert self._sys_gdn_S is not None
                        s_acc_tilde = self._sys_gdn_S
                        for page in pages:
                            s_entry_list.append(s_acc_tilde)
                            if page.compressed_gdn is not None:
                                s_acc_tilde = page.compressed_gdn.dequant_s_exit()
                                s_exit_deq_list.append(s_acc_tilde)
                            else:
                                assert page.gdn_P is not None and page.gdn_U is not None
                                s_acc_tilde = (
                                    s_acc_tilde @ page.gdn_P.astype(mx.float32)
                                ) + page.gdn_U.astype(mx.float32)
                                s_exit_deq_list.append(None)

                    p_ptr = 0
                    while p_ptr < len(pages):
                        if (d_idx, p_ptr) in selected_set:
                            st_p = p_ptr
                            while p_ptr < len(pages) and (d_idx, p_ptr) in selected_set:
                                p_ptr += 1
                            tok_st = pages[st_p].doc_tok_start
                            tok_en = pages[p_ptr - 1].doc_tok_end
                            sel_toks = art.tokens[tok_st:tok_en]
                            self._run_model_chunked(sel_toks, c_work)
                            cur_pos += len(sel_toks)
                            recomputed += len(sel_toks)
                            if self.has_linear:
                                gdn_S, conv_S = self._get_gdn_from_work_cache(c_work)
                        else:
                            st_p = p_ptr
                            while (
                                p_ptr < len(pages)
                                and (d_idx, p_ptr) not in selected_set
                            ):
                                if self.has_linear:
                                    assert gdn_S is not None
                                    gdn_S, _ = advance_page_gdn(
                                        gdn_S,
                                        pages[p_ptr],
                                        s_entry_list[p_ptr],
                                        use_propagator=use_prop,
                                        pre_dequant_s_tilde=s_exit_deq_list[p_ptr],
                                    )
                                p_ptr += 1
                            tok_st = pages[st_p].doc_tok_start
                            tok_en = pages[p_ptr - 1].doc_tok_end
                            cur_pos = self._write_shifted_doc_slice_inplace(
                                c_work, art, tok_st, tok_en, cur_pos
                            )
                            if self.has_linear:
                                last_tail = pages[p_ptr - 1].conv_tail
                                assert gdn_S is not None and last_tail is not None
                                conv_S = last_tail
                                self._set_gdn_on_work_cache(c_work, gdn_S, conv_S)

        if self.enable_tier2 and self.max_tier2_entries > 0 and len(arts) > 1:
            k_snap = mx.stack(
                [c_work[i].keys[..., :cur_pos, :] for i in self.attn_indices], axis=0
            )
            v_snap = mx.stack(
                [c_work[i].values[..., :cur_pos, :] for i in self.attn_indices], axis=0
            )
            to_ev = [k_snap, v_snap]
            if self.has_linear and gdn_S is not None and conv_S is not None:
                to_ev.extend([gdn_S, conv_S])
            mx.eval(*to_ev)
            self._tier2[meet_cap] = (
                frozenset(doc_ids),
                doc_tok_total,
                (k_snap, v_snap, gdn_S, conv_S, cur_pos),
            )
            self._tier2.move_to_end(meet_cap)
            while len(self._tier2) > self.max_tier2_entries:
                self._tier2.popitem(last=False)

        logits = self._run_model_chunked(q_toks, c_work)[:, -1:, :]
        mx.eval(logits)
        ttft_ms = (time.perf_counter() - t_start) * 1000.0

        fastforwarded = doc_tok_total - recomputed
        self.stats.live_prefilled_doc_tokens += recomputed
        self.stats.fastforwarded_doc_tokens += fastforwarded
        self.stats.query_prefilled_tokens += len(q_toks)

        ans, ids = self._greedy_decode_from_logits(logits, c_work, max_tokens)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return QueryOutcome(
            answer_text=ans,
            output_token_ids=ids,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            doc_tokens_total=doc_tok_total,
            doc_tokens_recomputed=recomputed,
            doc_tokens_fastforwarded=fastforwarded,
            source="tier1_linked",
            selected_pages=selected_log,
            final_logits=logits if return_logits else None,
        )

    def _greedy_decode_from_logits(
        self, logits: mx.array, cache_obj: list[Any], max_tokens: int
    ) -> tuple[str, list[int]]:
        eos_ids = frozenset(getattr(self.tokenizer, "eos_token_ids", ()))
        out_ids: list[int] = []
        cur_logits = logits
        for _ in range(max_tokens):
            nxt = int(mx.argmax(cur_logits[0, -1]).item())
            if nxt in eos_ids:
                break
            out_ids.append(nxt)
            cur_logits = self.model(mx.array([[nxt]]), cache=cache_obj)
        return self.tokenizer.decode(out_ids), out_ids


class PrefixBaselineEngine:
    """Exact-prefix baseline engine (``Full-Prefill`` when ``max_entries=0``, ``Prefix-Only`` / Marconi when ``max_entries>0``)."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        acl: AclProvider,
        *,
        system_prefix: str,
        per_principal_salt: bool,
        max_entries: int = 96,
        store_new_prefixes: bool = True,
        prefill_step_size: int = 512,
        lease_s: float = 30.0,
        clock: Clock | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.authorizer = LeaseAuthorizer(acl, lease_s=lease_s, clock=clock)
        self.per_principal_salt = per_principal_salt
        self.max_entries = max_entries
        self.store_new_prefixes = store_new_prefixes
        self.prefill_step_size = prefill_step_size
        self.stats = EngineStats()
        self._docs: dict[str, StoredDocument] = {}
        self._doc_tokens: dict[str, tuple[int, ...]] = {}
        self.sys_tokens = tuple(
            self.tokenizer.encode(system_prefix, add_special_tokens=False)
        )
        self._sys_cache = make_prompt_cache(self.model)
        if self.sys_tokens:
            self.model(mx.array(self.sys_tokens)[None], cache=self._sys_cache)
            mx.eval([c.state for c in self._sys_cache])
        self._prefix_store: OrderedDict[tuple[str, ...], list[Any]] = OrderedDict()

    @property
    def store_nbytes(self) -> int:
        return sum(
            sum(int(c.nbytes) for c in clist) for clist in self._prefix_store.values()
        )

    def put_document(self, doc_id: str, text: str) -> StoredDocument:
        prev = self._docs.get(doc_id)
        version = 1 if prev is None else prev.version + 1
        sha_hex = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc = StoredDocument(
            doc_id=doc_id, version=version, text=text, sha256_hex=sha_hex
        )
        self._docs[doc_id] = doc
        # Pre-tokenize documents on ingestion so PrefixBaselineEngine.query matches LmfKvHybridEngine.query timing
        self._doc_tokens[doc_id] = tuple(
            self.tokenizer.encode(text, add_special_tokens=False)
        )
        return doc

    def _run_chunked(self, token_ids: Sequence[int], cache_obj: list[Any]) -> mx.array:
        step = max(self.prefill_step_size, 64)
        logits: mx.array | None = None
        for st in range(0, len(token_ids), step):
            chunk = token_ids[st : st + step]
            logits = self.model(mx.array(chunk)[None], cache=cache_obj)
        assert logits is not None
        return logits

    def prewarm_document(self, principal: str, doc_id: str) -> None:
        """Pre-populate single-document prefix cache entry ``sys + doc_id``."""
        d = self._docs.get(doc_id)
        metas = [(d.doc_id, d.version, d.sha256_hex) if d is not None else None]
        cap = self.authorizer.authorize_and_mint(principal, metas, [doc_id])[0]
        salt = (principal,) if self.per_principal_salt else ("shared_meet",)
        key = salt + (cap,)
        if key not in self._prefix_store:
            dtoks = self.tokenizer.encode(
                self._docs[doc_id].text, add_special_tokens=False
            )
            c_work = _clone_cache_shallow(
                self._sys_cache, total_alloc=len(self.sys_tokens) + len(dtoks)
            )
            if dtoks:
                self._run_chunked(dtoks, c_work)
                mx.eval([c.state for c in c_work])
            self._store_prefix(key, c_work)

    def _store_prefix(self, key: tuple[str, ...], cache_obj: list[Any]) -> None:
        if self.max_entries <= 0:
            return
        snap = _clone_cache_shallow(cache_obj)
        mx.eval([c.state for c in snap])
        self._prefix_store[key] = snap
        self._prefix_store.move_to_end(key)
        while len(self._prefix_store) > self.max_entries:
            self._prefix_store.popitem(last=False)

    def query(
        self,
        principal: str,
        doc_ids: Sequence[str],
        query_suffix: str,
        *,
        max_tokens: int = 128,
        return_logits: bool = False,
    ) -> QueryOutcome:
        self.stats.total_queries += 1
        t0 = time.perf_counter()
        metas = [
            (d.doc_id, d.version, d.sha256_hex)
            if (d := self._docs.get(did)) is not None
            else None
            for did in doc_ids
        ]
        try:
            doc_caps = self.authorizer.authorize_and_mint(principal, metas, doc_ids)
        except Exception:
            self.stats.refused_queries += 1
            raise

        doc_tok_lists = [
            self._doc_tokens.get(did)
            or tuple(self.tokenizer.encode(self._docs[did].text, add_special_tokens=False))
            for did in doc_ids
        ]
        q_toks = self.tokenizer.encode(query_suffix, add_special_tokens=False)
        doc_tok_total = sum(len(x) for x in doc_tok_lists)
        total_alloc = (
            len(self.sys_tokens) + doc_tok_total + len(q_toks) + max_tokens + 16
        )

        salt = (principal,) if self.per_principal_salt else ("shared_meet",)
        best_k = 0
        c_work = None
        if self.max_entries > 0:
            for k in range(len(doc_caps), 0, -1):
                key = salt + tuple(doc_caps[:k])
                if key in self._prefix_store:
                    best_k = k
                    self._prefix_store.move_to_end(key)
                    c_work = _clone_cache_shallow(
                        self._prefix_store[key], total_alloc=total_alloc
                    )
                    break
        if c_work is None:
            c_work = _clone_cache_shallow(self._sys_cache, total_alloc=total_alloc)

        cached_doc_toks = sum(len(x) for x in doc_tok_lists[:best_k])
        recomp = sum(len(x) for x in doc_tok_lists[best_k:])

        if self.store_new_prefixes and self.max_entries > 0:
            for idx in range(best_k, len(doc_ids)):
                dtoks = doc_tok_lists[idx]
                if dtoks:
                    self._run_chunked(dtoks, c_work)
                    mx.eval([c.state for c in c_work])
                key = salt + tuple(doc_caps[: idx + 1])
                self._store_prefix(key, c_work)
            logits = self._run_chunked(q_toks, c_work)
        else:
            # Align the first-passage chunk boundary with prewarm_document(d_0) so
            # Full-Prefill and first-passage Prefix-Only share identical bfloat16 chunk steps.
            start_idx = best_k
            if best_k == 0 and len(doc_tok_lists) > 0 and doc_tok_lists[0]:
                logits = self._run_chunked(doc_tok_lists[0], c_work)
                start_idx = 1
            else:
                logits = None
            rem_toks: list[int] = []
            for idx in range(start_idx, len(doc_ids)):
                rem_toks.extend(doc_tok_lists[idx])
            rem_toks.extend(q_toks)
            if rem_toks:
                logits = self._run_chunked(rem_toks, c_work)
            assert logits is not None

        logits = logits[:, -1:, :]
        mx.eval(logits)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        self.stats.live_prefilled_doc_tokens += recomp
        self.stats.fastforwarded_doc_tokens += cached_doc_toks
        self.stats.query_prefilled_tokens += len(q_toks)

        eos_ids = frozenset(getattr(self.tokenizer, "eos_token_ids", ()))
        out_ids: list[int] = []
        cur_logits = logits
        for _ in range(max_tokens):
            nxt = int(mx.argmax(cur_logits[0, -1]).item())
            if nxt in eos_ids:
                break
            out_ids.append(nxt)
            cur_logits = self.model(mx.array([[nxt]]), cache=c_work)
        ans = self.tokenizer.decode(out_ids)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return QueryOutcome(
            answer_text=ans,
            output_token_ids=out_ids,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            doc_tokens_total=doc_tok_total,
            doc_tokens_recomputed=recomp,
            doc_tokens_fastforwarded=cached_doc_toks,
            source="prefix_hit" if best_k > 0 else "cold_full",
            selected_pages=[],
            final_logits=logits if return_logits else None,
        )


def measure_layerwise_kv_drift(
    engine: LmfKvHybridEngine,
    ordered_doc_ids: Sequence[str],
    principal: str,
) -> list[dict[str, float | int]]:
    """Measure relative L2 key and value drift across all full-attention layers on relocated docs."""
    return measure_spatial_and_layerwise_kv_drift(engine, ordered_doc_ids, principal)[
        "layerwise"
    ]


def measure_spatial_and_layerwise_kv_drift(
    engine: LmfKvHybridEngine,
    ordered_doc_ids: Sequence[str],
    principal: str,
    *,
    max_spatial_tokens: int = 512,
    spatial_bin_size: int = 16,
) -> dict[str, Any]:
    """Measure both layerwise KV drift and spatial token-position drift inside relocated passages."""
    metas = [
        (d.doc_id, d.version, d.sha256_hex)
        if (d := engine._docs.get(did)) is not None
        else None
        for did in ordered_doc_ids
    ]
    doc_caps = engine.authorizer.authorize_and_mint(principal, metas, ordered_doc_ids)
    arts: list[CompiledDocumentArtifact] = []
    for did, cap in zip(ordered_doc_ids, doc_caps):
        art = engine._tier1.get(cap)
        if art is None:
            art = engine._compile_document(engine._docs[did], cap)
            engine._tier1[cap] = art
        arts.append(art)

    total_toks = len(engine.sys_tokens) + sum(a.num_tokens for a in arts)
    c_true = _clone_cache_shallow(engine._sys_cache, total_alloc=total_toks + 8)
    all_doc_toks: list[int] = []
    for art in arts:
        all_doc_toks.extend(art.tokens)
    if all_doc_toks:
        engine._run_model_chunked(all_doc_toks, c_true)
    mx.eval([c.state for c in c_true])

    k_chunks = [engine._sys_keys, arts[0].first_pos_keys]
    v_chunks = [engine._sys_values, arts[0].first_pos_values]
    reloc_start = len(engine.sys_tokens) + arts[0].num_tokens
    cur_pos = reloc_start
    reloc_doc_ranges: list[tuple[int, int]] = []
    for art in arts[1:]:
        delta = cur_pos - len(engine.sys_tokens)
        k_chunks.append(
            rope_shift_keys(
                art.first_pos_keys,
                rotary_dim=engine.rotary_dim,
                rope_theta=engine.rope_theta,
                delta_pos=delta,
            )
        )
        v_chunks.append(art.first_pos_values)
        reloc_doc_ranges.append((cur_pos, cur_pos + art.num_tokens))
        cur_pos += art.num_tokens

    k_rel = mx.concatenate(k_chunks, axis=3).astype(mx.float32)
    v_rel = mx.concatenate(v_chunks, axis=3).astype(mx.float32)
    mx.eval(k_rel, v_rel)

    n_attn = len(engine.attn_indices)
    n_total_layers = len(engine.text_model.layers)
    layerwise: list[dict[str, float | int]] = []

    # Probe early (~1/8 depth), mid (~1/2 depth), and deep (~3/4 depth) attention layers for spatial drift
    probe_positions = sorted(
        {
            0,
            min(1, n_attn - 1),
            n_attn // 2,
            min(math.floor(0.75 * n_attn), n_attn - 1),
        }
    )
    spatial_by_layer: dict[int, list[float]] = {}
    n_bins = max_spatial_tokens // spatial_bin_size

    for pos, layer_idx in enumerate(engine.attn_indices):
        kt = c_true[layer_idx].keys[..., reloc_start:cur_pos, :].astype(mx.float32)
        vt = c_true[layer_idx].values[..., reloc_start:cur_pos, :].astype(mx.float32)
        kr = k_rel[pos, ..., reloc_start:cur_pos, :]
        vr = v_rel[pos, ..., reloc_start:cur_pos, :]
        k_tok_diff = mx.linalg.norm(kt - kr, axis=-1)  # [1, H_kv, T_rel]
        k_tok_norm = mx.maximum(mx.linalg.norm(kt, axis=-1), 1e-8)
        k_diff = float(mx.mean(k_tok_diff).item())
        k_norm = float(mx.mean(k_tok_norm).item())
        v_diff = float(mx.mean(mx.linalg.norm(vt - vr, axis=-1)).item())
        v_norm = float(mx.mean(mx.linalg.norm(vt, axis=-1)).item())
        layerwise.append(
            {
                "layer_idx": int(layer_idx),
                "depth_frac": round((int(layer_idx) + 1) / float(n_total_layers), 4),
                "key_rel_l2_drift": round(k_diff / max(k_norm, 1e-8), 4),
                "val_rel_l2_drift": round(v_diff / max(v_norm, 1e-8), 4),
            }
        )

        if pos in probe_positions:
            rel_tok = mx.mean(k_tok_diff / k_tok_norm, axis=(0, 1))
            mx.eval(rel_tok)
            bins_acc: list[list[float]] = [[] for _ in range(n_bins)]
            for d_st, d_en in reloc_doc_ranges:
                loc_st = d_st - reloc_start
                loc_len = min(d_en - d_st, max_spatial_tokens)
                for b_i in range(n_bins):
                    b_s = b_i * spatial_bin_size
                    b_e = min(b_s + spatial_bin_size, loc_len)
                    if b_s < loc_len and b_e > b_s:
                        val = float(
                            mx.mean(rel_tok[loc_st + b_s : loc_st + b_e]).item()
                        )
                        bins_acc[b_i].append(val)
            spatial_by_layer[int(layer_idx)] = [
                round(sum(xs) / len(xs), 4) if xs else 0.0 for xs in bins_acc
            ]

    return {
        "layerwise": layerwise,
        "spatial_bin_size": spatial_bin_size,
        "spatial_bin_centers": [
            i * spatial_bin_size + spatial_bin_size // 2 for i in range(n_bins)
        ],
        "spatial_key_drift_by_layer": spatial_by_layer,
    }
