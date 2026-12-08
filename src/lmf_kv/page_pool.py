"""Reference-counted Copy-On-Write 256-token KV PagePool for sibling-fork deduplication."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache

PAGE_SIZE = 256


@dataclass
class PhysicalKvPage:
    """Immutable 256-token full-attention KV page stacked across all attention layers.

    Shapes:
      - ``keys``:   ``[num_attn_layers, 1, num_kv_heads, PAGE_SIZE, head_dim]``
      - ``values``: ``[num_attn_layers, 1, num_kv_heads, PAGE_SIZE, head_dim]``
    """

    page_key: str
    keys: mx.array
    values: mx.array
    ref_count: int = 0

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.values.nbytes)


@dataclass
class SequenceBranch:
    """Page-table + tail KV buffer + recurrent states for one conversation branch."""

    tokens: list[int]
    pages: list[str] = field(default_factory=list)
    tail_keys: mx.array | None = None  # [num_attn_layers, 1, H_kv, L_tail, D]
    tail_values: mx.array | None = None
    tail_len: int = 0
    recurrent_caches: dict[int, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return len(self.pages) * PAGE_SIZE + self.tail_len

    @property
    def tail_kv_nbytes(self) -> int:
        if self.tail_keys is None or self.tail_len == 0:
            return 0
        return int(self.tail_keys.nbytes + self.tail_values.nbytes)

    @property
    def recurrent_nbytes(self) -> int:
        return sum(int(c.nbytes) for c in self.recurrent_caches.values())


class CowPagedKvPool:
    """Copy-on-write 256-token reference-counted KV page store for hybrid models.

    Eliminates prefix KV duplication across sibling forks (such as ``<think>``-stripped
    multi-turn reasoning histories and best-of-N branching rollouts) while reconstructing
    bit-identical ``mlx-lm`` prompt caches on checkout.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        attn_layer_indices: Sequence[int],
        page_size: int = PAGE_SIZE,
    ) -> None:
        self.num_layers = num_layers
        self.attn_layer_indices = tuple(attn_layer_indices)
        self.page_size = page_size
        self._pages: dict[str, PhysicalKvPage] = {}
        self._branches: dict[str, SequenceBranch] = {}

    @property
    def num_physical_pages(self) -> int:
        return len(self._pages)

    @property
    def physical_kv_nbytes(self) -> int:
        page_bytes = sum(p.nbytes for p in self._pages.values())
        tail_bytes = sum(b.tail_kv_nbytes for b in self._branches.values())
        return page_bytes + tail_bytes

    @property
    def physical_recurrent_nbytes(self) -> int:
        return sum(b.recurrent_nbytes for b in self._branches.values())

    @property
    def total_physical_nbytes(self) -> int:
        return self.physical_kv_nbytes + self.physical_recurrent_nbytes

    @property
    def unshared_equivalent_kv_nbytes(self) -> int:
        """KV bytes that contiguous per-branch KVCache (step=256) would allocate."""
        if not self._branches:
            return 0
        per_tok_bytes = self._bytes_per_token()
        total = 0
        for b in self._branches.values():
            n = b.total_tokens
            alloc = ((n + KVCache.step - 1) // KVCache.step) * KVCache.step
            total += alloc * per_tok_bytes
        return total

    def _bytes_per_token(self) -> int:
        for p in self._pages.values():
            return p.nbytes // self.page_size
        for b in self._branches.values():
            if b.tail_keys is not None and b.tail_len > 0:
                return b.tail_kv_nbytes // b.tail_keys.shape[3]
        return 0

    def _page_hash(
        self, scope: str, page_index: int, page_tokens: Sequence[int]
    ) -> str:
        raw = f"{scope}|idx={page_index}|" + ",".join(str(t) for t in page_tokens)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def store_branch(
        self,
        branch_id: str,
        tokens: Sequence[int],
        prompt_cache: Sequence[Any],
        *,
        scope_capability: str = "global",
    ) -> None:
        """Check in a model prompt_cache into immutable 256-token shared pages + tail."""
        if branch_id in self._branches:
            self.remove_branch(branch_id)

        tok_list = list(tokens)
        total_len = len(tok_list)
        n_full_pages = total_len // self.page_size
        tail_len = total_len - n_full_pages * self.page_size

        # Stack full-attention layers along axis 0: [L_attn, 1, H_kv, T, D]
        k_layers = []
        v_layers = []
        for idx in self.attn_layer_indices:
            c = prompt_cache[idx]
            k_layers.append(c.keys[..., :total_len, :])
            v_layers.append(c.values[..., :total_len, :])
        k_stacked = mx.stack(k_layers, axis=0) if total_len > 0 else None
        v_stacked = mx.stack(v_layers, axis=0) if total_len > 0 else None

        page_keys: list[str] = []
        for p_idx in range(n_full_pages):
            st = p_idx * self.page_size
            en = st + self.page_size
            pkey = self._page_hash(scope_capability, p_idx, tok_list[st:en])
            if pkey not in self._pages:
                kp = mx.contiguous(k_stacked[:, :, :, st:en, :])
                vp = mx.contiguous(v_stacked[:, :, :, st:en, :])
                mx.eval(kp, vp)
                self._pages[pkey] = PhysicalKvPage(
                    page_key=pkey, keys=kp, values=vp, ref_count=0
                )
            self._pages[pkey].ref_count += 1
            page_keys.append(pkey)

        tail_k = None
        tail_v = None
        if tail_len > 0 and k_stacked is not None:
            st = n_full_pages * self.page_size
            tail_k = mx.contiguous(k_stacked[:, :, :, st:total_len, :])
            tail_v = mx.contiguous(v_stacked[:, :, :, st:total_len, :])
            mx.eval(tail_k, tail_v)

        rec_caches: dict[int, Any] = {}
        attn_set = set(self.attn_layer_indices)
        for idx in range(self.num_layers):
            if idx not in attn_set:
                rec_caches[idx] = copy.deepcopy(prompt_cache[idx])

        self._branches[branch_id] = SequenceBranch(
            tokens=tok_list,
            pages=page_keys,
            tail_keys=tail_k,
            tail_values=tail_v,
            tail_len=tail_len,
            recurrent_caches=rec_caches,
        )

    def fork_branch(self, source_id: str, new_id: str) -> None:
        """Zero-copy fork sharing all immutable 256-token pages via ref-counting."""
        if new_id in self._branches:
            self.remove_branch(new_id)
        src = self._branches[source_id]
        for pkey in src.pages:
            self._pages[pkey].ref_count += 1
        self._branches[new_id] = SequenceBranch(
            tokens=list(src.tokens),
            pages=list(src.pages),
            tail_keys=mx.contiguous(src.tail_keys)
            if src.tail_keys is not None
            else None,
            tail_values=mx.contiguous(src.tail_values)
            if src.tail_values is not None
            else None,
            tail_len=src.tail_len,
            recurrent_caches={
                k: copy.deepcopy(v) for k, v in src.recurrent_caches.items()
            },
        )

    def remove_branch(self, branch_id: str) -> None:
        branch = self._branches.pop(branch_id, None)
        if branch is None:
            return
        for pkey in branch.pages:
            page = self._pages.get(pkey)
            if page is not None:
                page.ref_count -= 1
                if page.ref_count <= 0:
                    del self._pages[pkey]

    def find_longest_prefix_branch(
        self,
        query_tokens: Sequence[int],
        *,
        allowed_branches: Sequence[str] | None = None,
    ) -> tuple[str | None, int]:
        """Find the stored branch matching the longest exact prefix of ``query_tokens``."""
        candidates = (
            [self._branches[b] for b in allowed_branches if b in self._branches]
            if allowed_branches is not None
            else list(self._branches.values())
        )
        ids = (
            [b for b in allowed_branches if b in self._branches]
            if allowed_branches is not None
            else list(self._branches.keys())
        )
        best_id = None
        best_len = 0
        q_len = len(query_tokens)
        for bid, branch in zip(ids, candidates):
            b_len = len(branch.tokens)
            # Only exact full-branch prefix matches are valid for recurrent layers.
            if (
                b_len <= q_len
                and b_len > best_len
                and branch.tokens == list(query_tokens[:b_len])
            ):
                best_len = b_len
                best_id = bid
        return best_id, best_len

    def checkout_prompt_cache(self, branch_id: str) -> list[Any]:
        """Materialize a bit-exact ``mlx-lm`` prompt_cache from a branch's page table."""
        branch = self._branches[branch_id]
        total_len = branch.total_tokens
        attn_map = {
            layer_idx: pos for pos, layer_idx in enumerate(self.attn_layer_indices)
        }

        k_parts = [self._pages[pk].keys for pk in branch.pages]
        v_parts = [self._pages[pk].values for pk in branch.pages]
        if branch.tail_len > 0 and branch.tail_keys is not None:
            k_parts.append(branch.tail_keys)
            v_parts.append(branch.tail_values)

        if k_parts:
            k_full = mx.concatenate(k_parts, axis=3)  # [L_attn, 1, H_kv, T, D]
            v_full = mx.concatenate(v_parts, axis=3)
        else:
            k_full = None
            v_full = None

        out: list[Any] = []
        alloc = ((total_len + KVCache.step - 1) // KVCache.step) * KVCache.step
        for idx in range(self.num_layers):
            if idx in attn_map:
                kv = KVCache()
                if total_len > 0 and k_full is not None:
                    a_pos = attn_map[idx]
                    kl = k_full[a_pos]
                    vl = v_full[a_pos]
                    if alloc > total_len:
                        k_buf = mx.zeros(
                            (*kl.shape[:2], alloc, kl.shape[3]), dtype=kl.dtype
                        )
                        v_buf = mx.zeros(
                            (*vl.shape[:2], alloc, vl.shape[3]), dtype=vl.dtype
                        )
                        k_buf[..., :total_len, :] = kl
                        v_buf[..., :total_len, :] = vl
                        kv.keys = k_buf
                        kv.values = v_buf
                    else:
                        kv.keys = mx.contiguous(kl)
                        kv.values = mx.contiguous(vl)
                    kv.offset = total_len
                out.append(kv)
            else:
                rec = branch.recurrent_caches.get(idx)
                out.append(
                    copy.deepcopy(rec) if rec is not None else ArraysCache(size=2)
                )
        mx.eval([c.state for c in out])
        return out
