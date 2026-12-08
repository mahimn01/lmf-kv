"""Permission-factored hybrid KV + affine GatedDeltaNet serving engine on MLX."""

from __future__ import annotations

import copy
import hashlib
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import mlx.core as mx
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
    apply_affine_gdn_step,
    rope_shift_keys,
)
from .page_pool import PAGE_SIZE

LinkMode = Literal["full", "zero", "boundary", "no_gdn_prop"]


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
    B, S, _ = normed.shape
    if hasattr(la, "in_proj_qkv"):
        qkv = la.in_proj_qkv(normed)
        z = la.in_proj_z(normed).reshape(B, S, la.num_v_heads, la.head_v_dim)
        b_g = la.in_proj_b(normed)
        a_g = la.in_proj_a(normed)
        return qkv, z, b_g, a_g
    q, k, v, z, b_g, a_g = la.fix_query_key_value_ordering(
        la.in_proj_qkvz(normed), la.in_proj_ba(normed)
    )
    qkv = mx.concatenate(
        [q.reshape(B, S, -1), k.reshape(B, S, -1), v.reshape(B, S, -1)], axis=-1
    )
    return qkv, z, b_g, a_g


class LmfKvHybridEngine:
    """Two-tier capability-gated hybrid paged-KV + affine GatedDeltaNet engine."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        acl: AclProvider,
        *,
        system_prefix: str,
        page_size: int = PAGE_SIZE,
        select_pages_per_doc: int = 2,
        boundary_tokens: int = 16,
        enable_tier2: bool = True,
        max_tier2_entries: int = 64,
        operator_dtype: mx.Dtype = mx.bfloat16,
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
        self.boundary_tokens = boundary_tokens
        self.enable_tier2 = enable_tier2
        self.max_tier2_entries = max_tier2_entries
        self.operator_dtype = operator_dtype

        self.authorizer = LeaseAuthorizer(acl, lease_s=lease_s, clock=clock)
        self.stats = EngineStats()

        self._docs: dict[str, StoredDocument] = {}
        self._tier1: dict[str, CompiledDocumentArtifact] = {}
        self._tier2: OrderedDict[
            str,
            tuple[
                frozenset[str], int, tuple[mx.array, mx.array, mx.array, mx.array, int]
            ],
        ] = OrderedDict()
        self._principal_prompt_cache: dict[str, list[Any]] = {}

        self.linear_indices = tuple(
            i
            for i, l in enumerate(self.text_model.layers)
            if getattr(l, "is_linear", False)
        )
        self.attn_indices = tuple(
            i
            for i, l in enumerate(self.text_model.layers)
            if not getattr(l, "is_linear", False)
        )
        self.first_attn_idx = self.attn_indices[0]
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

        self._sys_gdn_S = mx.stack(
            [self._sys_cache[i][1] for i in self.linear_indices], axis=0
        )
        self._sys_conv = mx.stack(
            [self._sys_cache[i][0] for i in self.linear_indices], axis=0
        )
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
        mx.eval(self._sys_gdn_S, self._sys_conv, self._sys_keys, self._sys_values)

    @property
    def tier1_nbytes(self) -> int:
        return sum(art.nbytes for art in self._tier1.values())

    @property
    def tier2_nbytes(self) -> int:
        return sum(
            int(k_c.nbytes + v_c.nbytes + g_c.nbytes + c_c.nbytes)
            for _, _, (k_c, v_c, g_c, c_c, _) in self._tier2.values()
        )

    def clear_tier2(self) -> None:
        self._tier2.clear()

    def _evict_doc_caches(self, doc_id: str) -> None:
        stale_t1 = [k for k, art in self._tier1.items() if art.doc_id == doc_id]
        for k in stale_t1:
            del self._tier1[k]
        stale_t2 = [k for k, (dset, _, _) in self._tier2.items() if doc_id in dset]
        for k in stale_t2:
            del self._tier2[k]

    def put_document(self, doc_id: str, text: str) -> StoredDocument:
        prev = self._docs.get(doc_id)
        version = 1 if prev is None else prev.version + 1
        sha_hex = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc = StoredDocument(
            doc_id=doc_id, version=version, text=text, sha256_hex=sha_hex
        )
        self._docs[doc_id] = doc
        self._evict_doc_caches(doc_id)
        return doc

    def delete_document(self, doc_id: str) -> None:
        self._docs.pop(doc_id, None)
        self._evict_doc_caches(doc_id)

    def prewarm_document(self, principal: str, doc_id: str) -> str:
        """Authorize ``principal`` on ``doc_id`` and compile its Tier-1 artifact if absent."""
        d = self._docs.get(doc_id)
        metas = [(d.doc_id, d.version, d.sha256_hex) if d is not None else None]
        cap = self.authorizer.authorize_and_mint(principal, metas, [doc_id])[0]
        if cap not in self._tier1:
            self.stats.tier1_doc_compiles += 1
            self._tier1[cap] = self._compile_document(self._docs[doc_id], cap)
        else:
            self.stats.tier1_doc_hits += 1
        return cap

    def probe_free_text(self, principal: str, raw_text: str) -> tuple[bool, float]:
        """Execute a free-text prompt lookup isolated under principal-private capability.

        Used to test PROMPTPEEK timing side-channel resistance: raw free text never
        queries ``_tier1`` or ``_tier2`` document capabilities.
        """
        t0 = time.perf_counter()
        toks = self.tokenizer.encode(raw_text, add_special_tokens=False)
        cap = self.authorizer.principal_text_capability(principal, toks)
        hit = cap in self._principal_prompt_cache
        if not hit:
            c = copy.deepcopy(self._sys_cache)
            if toks:
                self.model(mx.array(toks)[None], cache=c)
                mx.eval([x.state for x in c])
            self._principal_prompt_cache[cap] = c
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hit, elapsed_ms

    def _compile_document(
        self, doc: StoredDocument, capability: str
    ) -> CompiledDocumentArtifact:
        dtoks = tuple(self.tokenizer.encode(doc.text, add_special_tokens=False))
        page_slices = [
            dtoks[i : i + self.page_size] for i in range(0, len(dtoks), self.page_size)
        ]
        c_cur = copy.deepcopy(self._sys_cache)
        cur_off = len(self.sys_tokens)
        compiled_pages: list[CompiledHybridPage] = []

        for ptoks in page_slices:
            Lp = len(ptoks)
            h = self.text_model.embed_tokens(mx.array(ptoks)[None])
            p_list: list[mx.array] = []
            u_list: list[mx.array] = []
            c_list: list[mx.array] = []
            k_list: list[mx.array] = []
            v_list: list[mx.array] = []

            for idx, layer in enumerate(self.text_model.layers):
                cc = c_cur[idx]
                if getattr(layer, "is_linear", False):
                    la = layer.linear_attn
                    normed = layer.input_layernorm(h)
                    qkv, z, b_g, a_g = _extract_gdn_qkvzab(la, normed)
                    conv_in = mx.concatenate([cc[0], qkv], axis=1)
                    conv_tail = mx.contiguous(
                        conv_in[:, -(la.conv_kernel_size - 1) :, :]
                    )
                    conv_out = nn.silu(la.conv1d(conv_in))
                    q_l, k_l, v_l = [
                        t.reshape(1, Lp, hh, dd)
                        for t, hh, dd in zip(
                            mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
                            [la.num_k_heads, la.num_k_heads, la.num_v_heads],
                            [la.head_k_dim, la.head_k_dim, la.head_v_dim],
                        )
                    ]
                    q_l, k_l = normalize_qk(
                        q_l, k_l, inv_scale=la.head_k_dim**-0.5, eps=1e-6
                    )
                    out_l, s_after = gated_delta_update(
                        q_l, k_l, v_l, a_g, b_g, la.A_log, la.dt_bias, cc[1]
                    )
                    eye_s = mx.broadcast_to(
                        mx.eye(la.head_k_dim, dtype=mx.float32),
                        (1, la.num_v_heads, la.head_k_dim, la.head_k_dim),
                    )
                    _, p_mat = gated_delta_update(
                        q_l,
                        k_l,
                        mx.zeros_like(v_l),
                        a_g,
                        b_g,
                        la.A_log,
                        la.dt_bias,
                        eye_s,
                    )
                    u_mat = s_after - (cc[1] @ p_mat)
                    cc[0] = conv_tail
                    cc[1] = s_after
                    h = h + la.out_proj(la.norm(out_l, z).reshape(1, Lp, -1))
                    h = h + layer.mlp(layer.post_attention_layernorm(h))

                    p_list.append(p_mat.astype(self.operator_dtype))
                    u_list.append(u_mat.astype(self.operator_dtype))
                    c_list.append(conv_tail)
                else:
                    h = layer(h, mask="causal", cache=cc)
                    k_list.append(
                        mx.contiguous(cc.keys[..., cur_off : cur_off + Lp, :])
                    )
                    v_list.append(
                        mx.contiguous(cc.values[..., cur_off : cur_off + Lp, :])
                    )

            k_stack = mx.stack(k_list, axis=0)
            v_stack = mx.stack(v_list, axis=0)
            p_stack = mx.stack(p_list, axis=0)
            u_stack = mx.stack(u_list, axis=0)
            conv_stack = mx.stack(c_list, axis=0)
            mx.eval(k_stack, v_stack, p_stack, u_stack, conv_stack)

            compiled_pages.append(
                CompiledHybridPage(
                    tokens=tuple(ptoks),
                    orig_offset=cur_off,
                    keys=k_stack,
                    values=v_stack,
                    gdn_P=p_stack,
                    gdn_U=u_stack,
                    conv_tail=conv_stack,
                )
            )
            cur_off += Lp

        total_doc = len(dtoks)
        first_k = mx.concatenate([p.keys for p in compiled_pages], axis=3)
        first_v = mx.concatenate([p.values for p in compiled_pages], axis=3)
        first_s = mx.stack([c_cur[i][1] for i in self.linear_indices], axis=0)
        first_c = mx.stack([c_cur[i][0] for i in self.linear_indices], axis=0)
        mx.eval(first_k, first_v, first_s, first_c)
        assert first_k.shape[3] == total_doc

        return CompiledDocumentArtifact(
            doc_id=doc.doc_id,
            version=doc.version,
            capability=capability,
            tokens=dtoks,
            sys_len=len(self.sys_tokens),
            pages=tuple(compiled_pages),
            first_pos_keys=first_k,
            first_pos_values=first_v,
            first_pos_gdn_S=first_s,
            first_pos_conv=first_c,
        )

    def _select_pages_at_first_attn(
        self,
        arts: Sequence[CompiledDocumentArtifact],
        q_toks: Sequence[int],
    ) -> tuple[set[tuple[int, int]], list[tuple[str, int, float]]]:
        """Score relocated pages (doc_idx >= 1) using Layer 0..first_attn_idx."""
        if len(arts) <= 1 or self.select_pages_per_doc <= 0:
            return set(), []

        # Fast-forward layers 0..first_attn_idx-1 across all docs to get query GDN context.
        n_early_lin = sum(1 for i in self.linear_indices if i < self.first_attn_idx)
        s_early = arts[0].first_pos_gdn_S[:n_early_lin]
        c_early = arts[0].first_pos_conv[:n_early_lin]

        k_first_parts = [
            self._sys_keys[0],
            arts[0].first_pos_keys[0],
        ]
        cur_pos = len(self.sys_tokens) + arts[0].num_tokens
        page_spans: list[tuple[int, str, int, int, int]] = []

        for d_idx in range(1, len(arts)):
            art = arts[d_idx]
            for p_idx, page in enumerate(art.pages):
                if n_early_lin > 0:
                    s_early = (
                        s_early @ page.gdn_P[:n_early_lin].astype(mx.float32)
                    ) + page.gdn_U[:n_early_lin].astype(mx.float32)
                    c_early = page.conv_tail[:n_early_lin]
                delta = cur_pos - page.orig_offset
                k_first_parts.append(
                    rope_shift_keys(
                        page.keys[0],
                        rotary_dim=self.rotary_dim,
                        rope_theta=self.rope_theta,
                        delta_pos=delta,
                    )
                )
                page_spans.append(
                    (d_idx, art.doc_id, p_idx, cur_pos, cur_pos + page.num_tokens)
                )
                cur_pos += page.num_tokens

        # Run layers 0..first_attn_idx-1 on q_toks
        hq = self.text_model.embed_tokens(mx.array(q_toks)[None])
        for lin_pos in range(n_early_lin):
            layer_idx = self.linear_indices[lin_pos]
            ac = ArraysCache(size=2)
            ac[0] = c_early[lin_pos]
            ac[1] = s_early[lin_pos]
            hq = self.text_model.layers[layer_idx](hq, mask=None, cache=ac)

        fa_layer = self.text_model.layers[self.first_attn_idx]
        fa = fa_layer.self_attn
        nq = fa_layer.input_layernorm(hq)
        q_proj_out = fa.q_proj(nq)
        if q_proj_out.shape[-1] == 2 * fa.num_attention_heads * fa.head_dim:
            qq, _ = mx.split(
                q_proj_out.reshape(1, len(q_toks), fa.num_attention_heads, -1),
                2,
                axis=-1,
            )
        else:
            qq = q_proj_out.reshape(1, len(q_toks), fa.num_attention_heads, -1)
        if hasattr(fa, "q_norm"):
            qq = fa.q_norm(qq)
        qq = fa.rope(qq.transpose(0, 2, 1, 3), offset=cur_pos)

        k_all = mx.concatenate(k_first_parts, axis=2)  # [1, H_kv, T_all, D]
        rep = fa.num_attention_heads // fa.num_key_value_heads
        if rep > 1:
            k_all = mx.repeat(k_all, rep, axis=1)
        scores = (
            qq.astype(mx.float32) @ k_all.astype(mx.float32).transpose(0, 1, 3, 2)
        ) * fa.scale
        probs = mx.softmax(scores, axis=-1)
        tok_mass = mx.mean(probs, axis=(0, 1, 2))
        mx.eval(tok_mass)

        by_doc: dict[int, list[tuple[float, int, str]]] = {}
        for d_idx, doc_id, p_idx, st, en in page_spans:
            mass = float(mx.sum(tok_mass[st:en]).item())
            by_doc.setdefault(d_idx, []).append((mass, p_idx, doc_id))

        selected: set[tuple[int, int]] = set()
        ranked_log: list[tuple[str, int, float]] = []
        for d_idx, items in by_doc.items():
            items.sort(reverse=True)
            for mass, p_idx, doc_id in items[: self.select_pages_per_doc]:
                selected.add((d_idx, p_idx))
                ranked_log.append((doc_id, p_idx, round(mass, 5)))
        ranked_log.sort(key=lambda x: x[2], reverse=True)
        return selected, ranked_log

    def _caches_from_evaluated_stacks(
        self,
        k_cat: mx.array,
        v_cat: mx.array,
        gdn_S: mx.array,
        conv_S: mx.array,
        total_offset: int,
    ) -> list[Any]:
        lin_map = {idx: pos for pos, idx in enumerate(self.linear_indices)}
        attn_map = {idx: pos for pos, idx in enumerate(self.attn_indices)}
        cache_out: list[Any] = []
        for idx in range(len(self.text_model.layers)):
            if idx in lin_map:
                lp = lin_map[idx]
                ac = ArraysCache(size=2)
                ac[0] = conv_S[lp]
                ac[1] = gdn_S[lp]
                cache_out.append(ac)
            else:
                ap = attn_map[idx]
                kv = KVCache()
                kv.keys = k_cat[ap]
                kv.values = v_cat[ap]
                kv.offset = total_offset
                cache_out.append(kv)
        return cache_out

    def _assemble_prompt_cache(
        self,
        k_chunks: list[mx.array],
        v_chunks: list[mx.array],
        gdn_S: mx.array,
        conv_S: mx.array,
        total_offset: int,
    ) -> list[Any]:
        k_cat, v_cat, gdn_S, conv_S = self._eval_linked_stacks(
            k_chunks, v_chunks, gdn_S, conv_S
        )
        return self._caches_from_evaluated_stacks(
            k_cat, v_cat, gdn_S, conv_S, total_offset
        )

    def _eval_linked_stacks(
        self,
        k_chunks: list[mx.array],
        v_chunks: list[mx.array],
        gdn_S: mx.array,
        conv_S: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        k_cat = k_chunks[0] if len(k_chunks) == 1 else mx.concatenate(k_chunks, axis=3)
        v_cat = v_chunks[0] if len(v_chunks) == 1 else mx.concatenate(v_chunks, axis=3)
        mx.eval(k_cat, v_cat, gdn_S, conv_S)
        return k_cat, v_cat, gdn_S, conv_S

    def _extract_stacks_from_cache(
        self, cache_obj: list[Any], start: int, stop: int
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        k_s = mx.stack(
            [cache_obj[i].keys[..., start:stop, :] for i in self.attn_indices], axis=0
        )
        v_s = mx.stack(
            [cache_obj[i].values[..., start:stop, :] for i in self.attn_indices], axis=0
        )
        g_s = mx.stack([cache_obj[i][1] for i in self.linear_indices], axis=0)
        c_s = mx.stack([cache_obj[i][0] for i in self.linear_indices], axis=0)
        return k_s, v_s, g_s, c_s

    def query(
        self,
        principal: str,
        doc_ids: Sequence[str],
        query_suffix: str,
        *,
        mode: LinkMode = "full",
        max_tokens: int = 128,
        return_logits: bool = False,
    ) -> QueryOutcome:
        self.stats.total_queries += 1
        t_start = time.perf_counter()

        # 1. Constant-shape pre-cache authorization gate (0 cache lookups on failure!)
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
        meet_cap = f"{mode}|" + self.authorizer.meet_capability(doc_caps)

        # 2. Check Tier-2 meet-capability cache (only after authorization succeeded!)
        if self.enable_tier2 and meet_cap in self._tier2:
            self.stats.tier2_meet_hits += 1
            self._tier2.move_to_end(meet_cap)
            _, doc_tok_total, (k_c, v_c, g_c, c_c, c_off) = self._tier2[meet_cap]
            c_work = self._caches_from_evaluated_stacks(k_c, v_c, g_c, c_c, c_off)
            self.stats.fastforwarded_doc_tokens += doc_tok_total
            logits = self.model(mx.array(q_toks)[None], cache=c_work)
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
                selected_pages=[],
                final_logits=logits if return_logits else None,
            )

        # 3. Fetch or compile Tier-1 single-document artifacts under single-doc capabilities.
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

        # Reset timer note: t_start covers full request TTFT (authorization + lookup/compile + link + query prefill).
        doc_tok_total = sum(a.num_tokens for a in arts)
        recomputed = 0
        selected_log: list[tuple[str, int, float]] = []

        # Start from exact position-0 snapshot of Document 0!
        k_chunks: list[mx.array] = [self._sys_keys, arts[0].first_pos_keys]
        v_chunks: list[mx.array] = [self._sys_values, arts[0].first_pos_values]
        gdn_S = arts[0].first_pos_gdn_S
        conv_S = arts[0].first_pos_conv
        cur_pos = len(self.sys_tokens) + arts[0].num_tokens

        if len(arts) > 1:
            if mode == "zero":
                selected_set: set[tuple[int, int]] = set()
                use_prop = True
            elif mode == "no_gdn_prop":
                selected_set, selected_log = self._select_pages_at_first_attn(
                    arts, q_toks
                )
                use_prop = False
            elif mode == "full":
                selected_set, selected_log = self._select_pages_at_first_attn(
                    arts, q_toks
                )
                use_prop = True
            elif mode == "boundary":
                selected_set = set()
                use_prop = True
            else:
                raise ValueError(f"Unknown LinkMode: {mode!r}")

            if mode == "boundary":
                # Sandwich boundary mode: refresh first b tokens and last b tokens per relocated doc,
                # affine fast-forward across interior full pages.
                b_tok = self.boundary_tokens
                for d_idx in range(1, len(arts)):
                    art = arts[d_idx]
                    pages = list(art.pages)
                    if len(pages) <= 2:
                        c_tmp = self._assemble_prompt_cache(
                            k_chunks, v_chunks, gdn_S, conv_S, cur_pos
                        )
                        self.model(mx.array(art.tokens)[None], cache=c_tmp)
                        mx.eval([c.state for c in c_tmp])
                        ks, vs, gdn_S, conv_S = self._extract_stacks_from_cache(
                            c_tmp, cur_pos, cur_pos + art.num_tokens
                        )
                        k_chunks.append(ks)
                        v_chunks.append(vs)
                        cur_pos += art.num_tokens
                        recomputed += art.num_tokens
                    else:
                        # Refresh head tokens (b_tok) + skip middle pages via affine span + refresh tail tokens (b_tok)
                        head_toks = pages[0].tokens[:b_tok]
                        c_tmp = self._assemble_prompt_cache(
                            k_chunks, v_chunks, gdn_S, conv_S, cur_pos
                        )
                        self.model(mx.array(head_toks)[None], cache=c_tmp)
                        mx.eval([c.state for c in c_tmp])
                        ks, vs, gdn_S, conv_S = self._extract_stacks_from_cache(
                            c_tmp, cur_pos, cur_pos + len(head_toks)
                        )
                        k_chunks.append(ks)
                        v_chunks.append(vs)
                        cur_pos += len(head_toks)
                        recomputed += len(head_toks)

                        # Remainder of page 0 + middle pages + prefix of last page fast-forwarded:
                        # Use interior whole pages [1 .. len(pages)-2] for exact page-operator alignment,
                        # and refresh remainder accurately if small, or slice KV of page 0 & last page!
                        rem0_len = pages[0].num_tokens - len(head_toks)
                        if rem0_len > 0:
                            delta0 = cur_pos - (pages[0].orig_offset + len(head_toks))
                            k_chunks.append(
                                rope_shift_keys(
                                    pages[0].keys[:, :, :, len(head_toks) :, :],
                                    rotary_dim=self.rotary_dim,
                                    rope_theta=self.rope_theta,
                                    delta_pos=delta0,
                                )
                            )
                            v_chunks.append(
                                pages[0].values[:, :, :, len(head_toks) :, :]
                            )
                            gdn_S = apply_affine_gdn_step(
                                gdn_S,
                                pages[0].gdn_P,
                                pages[0].gdn_U,
                                use_propagator=True,
                            )
                            conv_S = pages[0].conv_tail
                            cur_pos += rem0_len

                        mid_pages = pages[1:-1]
                        if mid_pages:
                            for mp in mid_pages:
                                gdn_S = apply_affine_gdn_step(
                                    gdn_S, mp.gdn_P, mp.gdn_U, use_propagator=True
                                )
                            conv_S = mid_pages[-1].conv_tail
                            delta_m = cur_pos - mid_pages[0].orig_offset
                            k_mid = mx.concatenate([p.keys for p in mid_pages], axis=3)
                            v_mid = mx.concatenate(
                                [p.values for p in mid_pages], axis=3
                            )
                            k_chunks.append(
                                rope_shift_keys(
                                    k_mid,
                                    rotary_dim=self.rotary_dim,
                                    rope_theta=self.rope_theta,
                                    delta_pos=delta_m,
                                )
                            )
                            v_chunks.append(v_mid)
                            cur_pos += sum(p.num_tokens for p in mid_pages)

                        last_p = pages[-1]
                        tail_n = min(b_tok, last_p.num_tokens)
                        keep_n = last_p.num_tokens - tail_n
                        if keep_n > 0:
                            delta_l = cur_pos - last_p.orig_offset
                            k_chunks.append(
                                rope_shift_keys(
                                    last_p.keys[:, :, :, :keep_n, :],
                                    rotary_dim=self.rotary_dim,
                                    rope_theta=self.rope_theta,
                                    delta_pos=delta_l,
                                )
                            )
                            v_chunks.append(last_p.values[:, :, :, :keep_n, :])
                            gdn_S = apply_affine_gdn_step(
                                gdn_S, last_p.gdn_P, last_p.gdn_U, use_propagator=True
                            )
                            conv_S = last_p.conv_tail
                            cur_pos += keep_n

                        tail_toks = last_p.tokens[keep_n:]
                        c_tmp = self._assemble_prompt_cache(
                            k_chunks, v_chunks, gdn_S, conv_S, cur_pos
                        )
                        self.model(mx.array(tail_toks)[None], cache=c_tmp)
                        mx.eval([c.state for c in c_tmp])
                        ks, vs, gdn_S, conv_S = self._extract_stacks_from_cache(
                            c_tmp, cur_pos, cur_pos + len(tail_toks)
                        )
                        k_chunks.append(ks)
                        v_chunks.append(vs)
                        cur_pos += len(tail_toks)
                        recomputed += len(tail_toks)
            else:
                # Group relocated pages into contiguous unselected spans vs contiguous selected runs!
                flat_items: list[tuple[bool, int, CompiledHybridPage]] = []
                for d_idx in range(1, len(arts)):
                    for p_idx, page in enumerate(arts[d_idx].pages):
                        flat_items.append(((d_idx, p_idx) in selected_set, d_idx, page))

                idx_ptr = 0
                while idx_ptr < len(flat_items):
                    is_sel, d_cur, _ = flat_items[idx_ptr]
                    if is_sel:
                        sel_toks: list[int] = []
                        while idx_ptr < len(flat_items) and flat_items[idx_ptr][0]:
                            sel_toks.extend(flat_items[idx_ptr][2].tokens)
                            idx_ptr += 1
                        c_tmp = self._assemble_prompt_cache(
                            k_chunks, v_chunks, gdn_S, conv_S, cur_pos
                        )
                        self.model(mx.array(sel_toks)[None], cache=c_tmp)
                        mx.eval([c.state for c in c_tmp])
                        ks, vs, gdn_S, conv_S = self._extract_stacks_from_cache(
                            c_tmp, cur_pos, cur_pos + len(sel_toks)
                        )
                        k_chunks.append(ks)
                        v_chunks.append(vs)
                        cur_pos += len(sel_toks)
                        recomputed += len(sel_toks)
                    else:
                        # Group contiguous unselected pages belonging to the SAME document
                        # (so orig_offset is contiguous and 1 single RoPE shift covers the whole span!).
                        span_pages: list[CompiledHybridPage] = []
                        while (
                            idx_ptr < len(flat_items)
                            and not flat_items[idx_ptr][0]
                            and flat_items[idx_ptr][1] == d_cur
                        ):
                            span_pages.append(flat_items[idx_ptr][2])
                            idx_ptr += 1
                        for sp in span_pages:
                            gdn_S = apply_affine_gdn_step(
                                gdn_S, sp.gdn_P, sp.gdn_U, use_propagator=use_prop
                            )
                        conv_S = span_pages[-1].conv_tail
                        delta_span = cur_pos - span_pages[0].orig_offset
                        k_span = mx.concatenate([p.keys for p in span_pages], axis=3)
                        v_span = mx.concatenate([p.values for p in span_pages], axis=3)
                        k_chunks.append(
                            rope_shift_keys(
                                k_span,
                                rotary_dim=self.rotary_dim,
                                rope_theta=self.rope_theta,
                                delta_pos=delta_span,
                            )
                        )
                        v_chunks.append(v_span)
                        cur_pos += sum(p.num_tokens for p in span_pages)

        k_cat, v_cat, gdn_S, conv_S = self._eval_linked_stacks(
            k_chunks, v_chunks, gdn_S, conv_S
        )
        if self.enable_tier2 and self.max_tier2_entries > 0 and len(arts) > 1:
            self._tier2[meet_cap] = (
                frozenset(doc_ids),
                doc_tok_total,
                (k_cat, v_cat, gdn_S, conv_S, cur_pos),
            )
            self._tier2.move_to_end(meet_cap)
            while len(self._tier2) > self.max_tier2_entries:
                self._tier2.popitem(last=False)

        c_work = self._caches_from_evaluated_stacks(
            k_cat, v_cat, gdn_S, conv_S, cur_pos
        )
        logits = self.model(mx.array(q_toks)[None], cache=c_work)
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
    """Controlled baseline for ``Isolated-Full`` (KVGov per-principal salt) and ``Mono-Prefix``."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        acl: AclProvider,
        *,
        system_prefix: str,
        per_principal_salt: bool,
        max_entries: int = 96,
        lease_s: float = 30.0,
        clock: Clock | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.authorizer = LeaseAuthorizer(acl, lease_s=lease_s, clock=clock)
        self.per_principal_salt = per_principal_salt
        self.max_entries = max_entries
        self.stats = EngineStats()
        self._docs: dict[str, StoredDocument] = {}
        self.sys_tokens = tuple(
            self.tokenizer.encode(system_prefix, add_special_tokens=False)
        )
        self._sys_cache = make_prompt_cache(self.model)
        if self.sys_tokens:
            self.model(mx.array(self.sys_tokens)[None], cache=self._sys_cache)
            mx.eval([c.state for c in self._sys_cache])
        # Keyed by ordered prefix capabilities (plus principal if per_principal_salt)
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
        return doc

    def prewarm_document(self, principal: str, doc_id: str) -> None:
        """Pre-populate single-document prefix cache entry for ``(principal, [doc_id])``."""
        d = self._docs.get(doc_id)
        metas = [(d.doc_id, d.version, d.sha256_hex) if d is not None else None]
        cap = self.authorizer.authorize_and_mint(principal, metas, [doc_id])[0]
        salt = (principal,) if self.per_principal_salt else ("shared_meet",)
        key = salt + (cap,)
        if key not in self._prefix_store:
            c_work = copy.deepcopy(self._sys_cache)
            dtoks = self.tokenizer.encode(
                self._docs[doc_id].text, add_special_tokens=False
            )
            if dtoks:
                self.model(mx.array(dtoks)[None], cache=c_work)
                mx.eval([c.state for c in c_work])
            self._store_prefix(key, c_work)

    def _store_prefix(self, key: tuple[str, ...], cache_obj: list[Any]) -> None:
        if self.max_entries <= 0:
            return
        self._prefix_store[key] = copy.deepcopy(cache_obj)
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

        salt = (principal,) if self.per_principal_salt else ("shared_meet",)
        best_k = 0
        c_work = None
        for k in range(len(doc_caps), 0, -1):
            key = salt + tuple(doc_caps[:k])
            if key in self._prefix_store:
                best_k = k
                self._prefix_store.move_to_end(key)
                c_work = copy.deepcopy(self._prefix_store[key])
                break
        if c_work is None:
            c_work = copy.deepcopy(self._sys_cache)

        doc_tok_lists = [
            self.tokenizer.encode(self._docs[did].text, add_special_tokens=False)
            for did in doc_ids
        ]
        doc_tok_total = sum(len(x) for x in doc_tok_lists)
        cached_doc_toks = sum(len(x) for x in doc_tok_lists[:best_k])
        recomp = 0
        for idx in range(best_k, len(doc_ids)):
            dtoks = doc_tok_lists[idx]
            if dtoks:
                self.model(mx.array(dtoks)[None], cache=c_work)
                mx.eval([c.state for c in c_work])
            recomp += len(dtoks)
            key = salt + tuple(doc_caps[: idx + 1])
            self._store_prefix(key, c_work)

        q_toks = self.tokenizer.encode(query_suffix, add_special_tokens=False)
        logits = self.model(mx.array(q_toks)[None], cache=c_work)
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
    metas = [
        (d.doc_id, d.version, d.sha256_hex)
        if (d := engine._docs.get(did)) is not None
        else None
        for did in ordered_doc_ids
    ]
    doc_caps = engine.authorizer.authorize_and_mint(principal, metas, ordered_doc_ids)
    arts = []
    for did, cap in zip(ordered_doc_ids, doc_caps):
        art = engine._tier1.get(cap)
        if art is None:
            art = engine._compile_document(engine._docs[did], cap)
            engine._tier1[cap] = art
        arts.append(art)

    # Full sequential reference cache
    c_true = copy.deepcopy(engine._sys_cache)
    for did in ordered_doc_ids:
        dtoks = engine.tokenizer.encode(
            engine._docs[did].text, add_special_tokens=False
        )
        engine.model(mx.array(dtoks)[None], cache=c_true)
    mx.eval([c.state for c in c_true])

    # Relocated independent KV stack
    k_chunks = [engine._sys_keys, arts[0].first_pos_keys]
    v_chunks = [engine._sys_values, arts[0].first_pos_values]
    reloc_start = len(engine.sys_tokens) + arts[0].num_tokens
    cur_pos = reloc_start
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
        cur_pos += art.num_tokens

    k_rel = mx.concatenate(k_chunks, axis=3).astype(mx.float32)
    v_rel = mx.concatenate(v_chunks, axis=3).astype(mx.float32)
    mx.eval(k_rel, v_rel)

    report = []
    for pos, layer_idx in enumerate(engine.attn_indices):
        kt = c_true[layer_idx].keys[..., reloc_start:cur_pos, :].astype(mx.float32)
        vt = c_true[layer_idx].values[..., reloc_start:cur_pos, :].astype(mx.float32)
        kr = k_rel[pos, ..., reloc_start:cur_pos, :]
        vr = v_rel[pos, ..., reloc_start:cur_pos, :]
        k_diff = float(mx.mean(mx.linalg.norm(kt - kr, axis=-1)).item())
        k_norm = float(mx.mean(mx.linalg.norm(kt, axis=-1)).item())
        v_diff = float(mx.mean(mx.linalg.norm(vt - vr, axis=-1)).item())
        v_norm = float(mx.mean(mx.linalg.norm(vt, axis=-1)).item())
        report.append(
            {
                "layer_idx": int(layer_idx),
                "key_rel_l2_drift": round(k_diff / max(k_norm, 1e-8), 4),
                "val_rel_l2_drift": round(v_diff / max(v_norm, 1e-8), 4),
            }
        )
    return report
