"""Experiment 1: Live Sibling-Fork Paged KV Memory, PROMPTPEEK Timing Audit, and Real PR Trace Sharing.

Tests Pre-Registered Hypotheses H1 and H2 on Apple Silicon (MLX):
  - Part 1A (H2): Live Qwen3.5-4B-4bit and Qwen3.5-9B-4bit 5-turn <think>-stripping sibling-fork
    conversations (~14k tokens) and 8-way best-of-N branching rollouts, comparing physical KV bytes
    and verifying bit-exact (mx.array_equal) greedy token continuations.
  - Part 1B (H1.1 & H1.2): Live Qwen3.5-4B-4bit PROMPTPEEK timing side-channel audit (1,000 paired
    Hot/Cold probes for doc_id requests + 1,000 paired Hot/Cold probes for verbatim pasted secret
    free-text, plus unprotected global-cache positive control) and push / lost-push lease revocation.
  - Part 1C (H1.3): Real 102-PR multi-file co-access trace (ml-explore/mlx + nautechsystems/nautilus_trader,
    207 entitled multi-file queries across 66 principals) comparing prefill token compute across
    KVGov, Mono-Prefix, and LMF-KV.
"""

from __future__ import annotations

import bisect
import copy
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from lmf_kv import (
    CowPagedKvPool,
    InMemoryAcl,
    LmfKvHybridEngine,
    ManualClock,
    Refused,
)

MASTER_SEED = 20261207
MODELS_H2 = [
    "mlx-community/Qwen3.5-4B-4bit",
    "mlx-community/Qwen3.5-9B-4bit",
]
MODEL_SECURITY = "mlx-community/Qwen3.5-4B-4bit"


def _welch_t_and_p(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Two-sample Welch's t-statistic and normal/Student two-sided p-value."""
    n1, n2 = len(xs), len(ys)
    m1 = sum(xs) / n1
    m2 = sum(ys) / n2
    v1 = sum((x - m1) ** 2 for x in xs) / max(n1 - 1, 1)
    v2 = sum((y - m2) ** 2 for y in ys) / max(n2 - 1, 1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se < 1e-15:
        return 0.0, 1.0
    t_stat = (m1 - m2) / se
    # For df >= 200, erfc normal tail is accurate to < 4e-4; compute exact erfc p-value.
    p_val = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return t_stat, p_val


def _binned_mutual_information_bits(
    latencies: list[float], labels: list[int], num_bins: int = 10
) -> tuple[float, float]:
    """Return (plugin_mi_bits, miller_madow_corrected_mi_bits) using value-based quantile edges.

    Crucially, equal latency measurements x_1 == x_2 (such as tied 41.67 ns Mach clock ticks on
    1.4 us pre-cache refusals) MUST map to the identical bin B(x_1) == B(x_2); breaking ties by
    array index violates the Data Processing Inequality when Hot and Cold arrays are concatenated.
    """
    n = len(latencies)
    assert n == len(labels) and n > 0
    sorted_vals = sorted(latencies)
    edges = [sorted_vals[(b * n) // num_bins] for b in range(1, num_bins)]
    bin_of = [bisect.bisect_right(edges, x) for x in latencies]

    joint = [[0, 0] for _ in range(num_bins)]
    c_lbl = [0, 0]
    c_bin = [0] * num_bins
    for b, y in zip(bin_of, labels):
        joint[b][y] += 1
        c_lbl[y] += 1
        c_bin[b] += 1

    mi_plugin = 0.0
    non_empty_joint = 0
    non_empty_bins = sum(1 for c in c_bin if c > 0)
    non_empty_lbls = sum(1 for c in c_lbl if c > 0)
    for b in range(num_bins):
        for y in (0, 1):
            cnt = joint[b][y]
            if cnt > 0:
                non_empty_joint += 1
                p_by = cnt / n
                p_b = c_bin[b] / n
                p_y = c_lbl[y] / n
                mi_plugin += p_by * math.log2(p_by / (p_b * p_y))

    # Miller-Madow finite-sample bias correction in bits: (K_joint - K_bin - K_y + 1) / (2 * N * ln 2)
    mm_bias = max(0, non_empty_joint - non_empty_bins - non_empty_lbls + 1) / (
        2.0 * n * math.log(2.0)
    )
    mi_mm = max(0.0, mi_plugin - mm_bias)
    return mi_plugin, mi_mm


def _kv_exact_nbytes(cache_list: list[Any], attn_indices: tuple[int, ...]) -> int:
    """Exact active (unpadded) full-attention KV bytes across a prompt cache."""
    total = 0
    for idx in attn_indices:
        kv = cache_list[idx]
        if kv.keys is None:
            continue
        off = kv.offset
        total += int(kv.keys[..., :off, :].nbytes) + int(kv.values[..., :off, :].nbytes)
    return total


def _kv_allocated_nbytes(cache_list: list[Any], attn_indices: tuple[int, ...]) -> int:
    """Allocated buffer bytes (including KVCache.step=256 rounding) in a contiguous KVCache."""
    return sum(int(cache_list[idx].nbytes) for idx in attn_indices)


def _greedy_tokens(
    model: Any, prompt_tokens: list[int], cache_obj: list[Any], n_gen: int
) -> list[int]:
    c_work = copy.deepcopy(cache_obj)
    logits = model(mx.array(prompt_tokens)[None], cache=c_work)
    out: list[int] = []
    for _ in range(n_gen):
        nxt = int(mx.argmax(logits[0, -1]).item())
        out.append(nxt)
        logits = model(mx.array([[nxt]]), cache=c_work)
    mx.eval(logits)
    return out


def _build_deterministic_token_chunk(
    tokenizer: Any, seed_tag: str, target_len: int
) -> list[int]:
    base_sentences = [
        f"[{seed_tag}] Subsystem telemetry report: ring-buffer watermark=8192, commit_epoch=419, quorum_rtt_ms=1.84. ",
        "Invariant check: all monotonic sequence leases must commit prior to page table pointer publication. ",
        "Delta-rule state norm remains bounded under orthogonal key rotation and causal sliding-window conv1d. ",
        "Audit log record: principal capability verified against group epoch counter with zero cross-tenant leakage. ",
    ]
    block_toks = tokenizer.encode("".join(base_sentences), add_special_tokens=False)
    out: list[int] = []
    salt_i = 0
    while len(out) < target_len:
        prefix = tokenizer.encode(f"\n# block-{salt_i}: ", add_special_tokens=False)
        out.extend(prefix)
        out.extend(block_toks)
        salt_i += 1
    return out[:target_len]


def run_part_1a_sibling_fork_and_branching() -> list[dict[str, Any]]:
    print(
        "\n=== Part 1A: Live Sibling-Fork & Best-of-N Paged KV Memory (H2) ===",
        flush=True,
    )
    results_1a: list[dict[str, Any]] = []

    for model_id in MODELS_H2:
        print(f"Loading {model_id} ...", flush=True)
        model, tokenizer = load(model_id)
        text_model = (
            model.model.language_model
            if hasattr(model.model, "language_model")
            else model.model
        )
        num_layers = len(text_model.layers)
        attn_indices = tuple(
            i
            for i, l in enumerate(text_model.layers)
            if not getattr(l, "is_linear", False)
        )

        # ------------------------------------------------------------------
        # Workload 1: 5-Turn Growing Reasoning Session (~14k tokens) with <think>-stripping
        # Each turn appends 2,800 new context/user tokens to the trunk, generates 96 <think> tokens
        # + 32 visible answer tokens. Next turn strips the 96 <think> tokens and appends the 32
        # visible answer tokens to the trunk, so every retained ASSISTANT_t state is a sibling leaf!
        # ------------------------------------------------------------------
        pool_chat = CowPagedKvPool(
            num_layers=num_layers, attn_layer_indices=attn_indices, page_size=256
        )
        trunk_cache = make_prompt_cache(model)
        trunk_tokens: list[int] = []

        contiguous_branches: dict[str, tuple[list[int], list[Any]]] = {}
        # In Move A's ancestor-dehydrated prefix cache, USER_t prefixes get dehydrated once
        # ASSISTANT_t extends them, leaving the 5 sibling ASSISTANT_1..5 leaves hydrated!
        dehydrated_ancestor_hydrated_leaves: dict[str, list[Any]] = {}

        for turn in range(1, 6):
            user_delta = _build_deterministic_token_chunk(
                tokenizer, f"turn{turn}_user", 2768
            )
            think_delta = _build_deterministic_token_chunk(
                tokenizer, f"turn{turn}_think_cot", 96
            )
            answer_delta = _build_deterministic_token_chunk(
                tokenizer, f"turn{turn}_final_ans", 32
            )

            # Advance canonical trunk through USER_t
            model(mx.array(user_delta)[None], cache=trunk_cache)
            mx.eval([c.state for c in trunk_cache])
            trunk_tokens.extend(user_delta)

            # Fork ASSISTANT_t branch containing <think> + answer (128 tokens)
            asst_cache = copy.deepcopy(trunk_cache)
            asst_delta = think_delta + answer_delta
            model(mx.array(asst_delta)[None], cache=asst_cache)
            mx.eval([c.state for c in asst_cache])
            asst_full_tokens = list(trunk_tokens) + asst_delta

            bid = f"turn_{turn}_asst"
            contiguous_branches[bid] = (asst_full_tokens, asst_cache)
            dehydrated_ancestor_hydrated_leaves[bid] = asst_cache
            pool_chat.store_branch(
                bid, asst_full_tokens, asst_cache, scope_capability="reasoning_session"
            )

            # Next turn strips <think> and extends USER_t with only the 32 visible answer tokens!
            model(mx.array(answer_delta)[None], cache=trunk_cache)
            mx.eval([c.state for c in trunk_cache])
            trunk_tokens.extend(answer_delta)

        # Verify bit-exact 16-token greedy continuation on EVERY retained sibling branch!
        followup_toks = tokenizer.encode(
            "\nFollow-up verification check: state the active commit_epoch.",
            add_special_tokens=False,
        )
        exact_matches_chat = 0
        for bid, (_, orig_cache) in contiguous_branches.items():
            restored_cache = pool_chat.checkout_prompt_cache(bid)
            ref_gen = _greedy_tokens(model, followup_toks, orig_cache, n_gen=16)
            cow_gen = _greedy_tokens(model, followup_toks, restored_cache, n_gen=16)
            if ref_gen == cow_gen:
                exact_matches_chat += 1

        # Contiguous LRUPromptCache without dehydration retains BOTH the 5 USER_t intermediate caches
        # (if cached on turn boundaries) or at minimum the 5 sibling ASSISTANT_t branches;
        # specifically:
        #   - Contiguous-AllStops (USER_1..5 + ASST_1..5 in standard server cache)
        #   - Ancestor-Dehydrated (Move A: USER_1..5 KV dehydrated, 5 sibling ASST_1..5 leaves hydrated)
        #   - LMF-KV CowPagedKvPool (all 5 ASST_1..5 sibling leaves + final trunk deduplicated at 256-tok pages)
        sibling_leaf_kv_bytes = sum(
            _kv_exact_nbytes(c, attn_indices) for _, c in contiguous_branches.values()
        )
        sibling_leaf_alloc_kv_bytes = sum(
            _kv_allocated_nbytes(c, attn_indices)
            for _, c in contiguous_branches.values()
        )
        # In standard mlx-lm server without ancestor dehydration, each turn caches prompt checkpoint USER_t
        # AND response checkpoint ASST_t (2 checkpoints per turn = ~2x sibling_leaf_kv_bytes):
        user_prefix_kv_bytes = sum(
            # USER_t length is len(asst_full_tokens) - 128; exact KV bytes scale linearly with offset
            int(_kv_exact_nbytes(c, attn_indices) * ((len(toks) - 128) / len(toks)))
            for toks, c in contiguous_branches.values()
        )
        contiguous_lru_10entry_kv_bytes = sibling_leaf_kv_bytes + user_prefix_kv_bytes
        cow_chat_kv_bytes = pool_chat.physical_kv_nbytes
        cow_chat_rec_bytes = pool_chat.physical_recurrent_nbytes

        # ------------------------------------------------------------------
        # Workload 2: 8-Way Best-of-N Mid-Thought Branching Rollout (4,096 shared + 8 x 160 rollout)
        # ------------------------------------------------------------------
        pool_bon = CowPagedKvPool(
            num_layers=num_layers, attn_layer_indices=attn_indices, page_size=256
        )
        shared_prompt = _build_deterministic_token_chunk(
            tokenizer, "bon_shared_trunk", 4096
        )
        base_bon_cache = make_prompt_cache(model)
        model(mx.array(shared_prompt)[None], cache=base_bon_cache)
        mx.eval([c.state for c in base_bon_cache])

        bon_branches: dict[str, list[Any]] = {}
        for r in range(8):
            rc = copy.deepcopy(base_bon_cache)
            r_delta = _build_deterministic_token_chunk(
                tokenizer, f"bon_rollout_path_{r}", 160
            )
            model(mx.array(r_delta)[None], cache=rc)
            mx.eval([c.state for c in rc])
            rbid = f"rollout_{r}"
            bon_branches[rbid] = rc
            pool_bon.store_branch(
                rbid, shared_prompt + r_delta, rc, scope_capability="bon_session"
            )

        exact_matches_bon = 0
        for rbid, orig_rc in bon_branches.items():
            restored_rc = pool_bon.checkout_prompt_cache(rbid)
            if _greedy_tokens(
                model, followup_toks, orig_rc, n_gen=12
            ) == _greedy_tokens(model, followup_toks, restored_rc, n_gen=12):
                exact_matches_bon += 1

        bon_unshared_kv_bytes = sum(
            _kv_exact_nbytes(rc, attn_indices) for rc in bon_branches.values()
        )
        bon_cow_kv_bytes = pool_bon.physical_kv_nbytes

        row = {
            "model": model_id,
            "chat_5turn_sibling_fork": {
                "final_context_tokens": len(trunk_tokens),
                "retained_sibling_branches": len(contiguous_branches),
                "contiguous_lru_with_ancestors_kv_mb": round(
                    contiguous_lru_10entry_kv_bytes / (1024**2), 2
                ),
                "ancestor_dehydrated_sibling_leaves_kv_mb": round(
                    sibling_leaf_kv_bytes / (1024**2), 2
                ),
                "ancestor_dehydrated_allocated_kv_mb": round(
                    sibling_leaf_alloc_kv_bytes / (1024**2), 2
                ),
                "lmf_kv_cow_paged_kv_mb": round(cow_chat_kv_bytes / (1024**2), 2),
                "lmf_kv_recurrent_state_mb": round(cow_chat_rec_bytes / (1024**2), 2),
                "lmf_kv_unique_physical_pages": pool_chat.num_physical_pages,
                "kv_reduction_vs_contiguous_lru_x": round(
                    contiguous_lru_10entry_kv_bytes / max(cow_chat_kv_bytes, 1), 3
                ),
                "kv_reduction_vs_ancestor_dehydrated_x": round(
                    sibling_leaf_kv_bytes / max(cow_chat_kv_bytes, 1), 3
                ),
                "bit_exact_greedy_continuations": f"{exact_matches_chat}/{len(contiguous_branches)}",
                "all_continuations_bit_exact": exact_matches_chat
                == len(contiguous_branches),
            },
            "best_of_8_branching": {
                "shared_prefix_tokens": 4096,
                "rollout_tokens_per_branch": 160,
                "num_branches": 8,
                "unshared_per_branch_kv_mb": round(
                    bon_unshared_kv_bytes / (1024**2), 2
                ),
                "lmf_kv_cow_paged_kv_mb": round(bon_cow_kv_bytes / (1024**2), 2),
                "lmf_kv_unique_physical_pages": pool_bon.num_physical_pages,
                "kv_reduction_x": round(
                    bon_unshared_kv_bytes / max(bon_cow_kv_bytes, 1), 3
                ),
                "bit_exact_greedy_continuations": f"{exact_matches_bon}/8",
                "all_continuations_bit_exact": exact_matches_bon == 8,
            },
        }
        print(json.dumps(row, indent=2), flush=True)
        results_1a.append(row)

        del (
            pool_chat,
            pool_bon,
            trunk_cache,
            contiguous_branches,
            dehydrated_ancestor_hydrated_leaves,
            bon_branches,
            model,
            tokenizer,
        )
        gc.collect()
        mx.clear_cache()

    return results_1a


def run_part_1b_promptpeek_and_revocation() -> dict[str, Any]:
    print(
        "\n=== Part 1B: Live PROMPTPEEK Timing Side-Channel & Revocation Audit (H1.1 & H1.2) ===",
        flush=True,
    )
    rng = random.Random(MASTER_SEED)
    model, tokenizer = load(MODEL_SECURITY)

    acl = InMemoryAcl()
    acl.add_user("alice", {"eng", "sec"})
    acl.add_user("bob", {"sec"})
    acl.add_user("eve", {"eng"})
    acl.set_doc_acl("eng_public", {"eng"})
    acl.set_doc_acl("sec_target", {"sec"})

    clock = ManualClock(10_000.0)
    eng = LmfKvHybridEngine(
        model,
        tokenizer,
        acl,
        system_prefix="You are a multi-tenant enterprise assistant.\n",
        page_size=256,
        select_pages_per_doc=2,
        lease_s=30.0,
        clock=clock,
    )

    pub_toks = _build_deterministic_token_chunk(tokenizer, "eng_public_doc", 1320)
    sec_toks = _build_deterministic_token_chunk(tokenizer, "sec_restricted_doc", 1320)
    pub_text = tokenizer.decode(pub_toks)
    sec_text = tokenizer.decode(sec_toks)
    eng.put_document("eng_public", pub_text)
    eng.put_document("sec_target", sec_text)
    eng.prewarm_document("alice", "eng_public")

    # Warm-up GPU / allocator and snapshot Alice's compiled GPU-resident Tier-1 & Tier-2 entries
    # so Hot/Cold toggling toggles actual GPU cache residency without redundant victim recompilation.
    sec_cap = eng.prewarm_document("alice", "sec_target")
    _ = eng.query(
        "alice",
        ["eng_public", "sec_target"],
        "\nQ: Check quorum.\nA:",
        max_tokens=1,
    )
    saved_sec_t1 = eng._tier1[sec_cap]
    saved_sec_t2 = dict(eng._tier2)

    # Pre-register ephemeral attacker principals so ACL dictionary size is strictly constant during probes.
    for pair_idx in range(500):
        for sub_idx in (0, 1):
            acl.add_user(f"eve_probe_{pair_idx}_{sub_idx}", {"eng"})

    # ------------------------------------------------------------------
    # Probe Family 1: 1,000 paired unauthorized doc_id probes (500 Hot vs 500 Cold)
    # Interleaved AB/BA randomized pairs so clock/thermal drift cancels out.
    # ------------------------------------------------------------------
    docid_hot_ms: list[float] = []
    docid_cold_ms: list[float] = []

    for pair_idx in range(500):
        hot_first = rng.random() < 0.5
        schedule = (True, False) if hot_first else (False, True)
        for is_hot in schedule:
            if is_hot:
                eng._tier1[sec_cap] = saved_sec_t1
                eng._tier2.update(saved_sec_t2)
            else:
                eng._evict_doc_caches("sec_target")

            t0 = time.perf_counter()
            refused = False
            try:
                eng.query(
                    "eve",
                    ["eng_public", "sec_target"],
                    "\nQ: Check quorum.\nA:",
                    max_tokens=1,
                )
            except Refused:
                refused = True
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert refused, "Unauthorized probe MUST be refused!"
            if is_hot:
                docid_hot_ms.append(dt_ms)
            else:
                docid_cold_ms.append(dt_ms)

    t_docid_all, p_docid_all = _welch_t_and_p(docid_hot_ms, docid_cold_ms)
    t_docid_b1, _ = _welch_t_and_p(docid_hot_ms[:250], docid_cold_ms[:250])
    t_docid_b2, _ = _welch_t_and_p(docid_hot_ms[250:], docid_cold_ms[250:])
    mi_docid_plug, mi_docid_mm = _binned_mutual_information_bits(
        docid_hot_ms + docid_cold_ms, [1] * 500 + [0] * 500
    )

    # Stationary 20 x 25-probe randomized AB/BA blocks (500 Hot + 500 Cold) without per-probe list allocation
    stat_hot_ms: list[float] = []
    stat_cold_ms: list[float] = []
    for _ in range(20):
        hot_first = rng.random() < 0.5
        schedule = (True, False) if hot_first else (False, True)
        for is_hot in schedule:
            if is_hot:
                eng._tier1[sec_cap] = saved_sec_t1
                eng._tier2.update(saved_sec_t2)
            else:
                eng._evict_doc_caches("sec_target")
            # One warmup call after harness toggle so CPython arena state is identical across all 25 probes
            try:
                eng.query(
                    "eve",
                    ["eng_public", "sec_target"],
                    "\nQ: Check quorum.\nA:",
                    max_tokens=1,
                )
            except Refused:
                pass
            for _ in range(25):
                t0 = time.perf_counter()
                try:
                    eng.query(
                        "eve",
                        ["eng_public", "sec_target"],
                        "\nQ: Check quorum.\nA:",
                        max_tokens=1,
                    )
                except Refused:
                    pass
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if is_hot:
                    stat_hot_ms.append(dt_ms)
                else:
                    stat_cold_ms.append(dt_ms)

    t_stat_all, p_stat_all = _welch_t_and_p(stat_hot_ms, stat_cold_ms)
    t_stat_b1, _ = _welch_t_and_p(stat_hot_ms[:250], stat_cold_ms[:250])
    t_stat_b2, _ = _welch_t_and_p(stat_hot_ms[250:], stat_cold_ms[250:])
    mi_stat_plug, mi_stat_mm = _binned_mutual_information_bits(
        stat_hot_ms + stat_cold_ms, [1] * 500 + [0] * 500
    )

    # ------------------------------------------------------------------
    # Probe Family 2: 1,000 paired verbatim pasted secret-text PROMPTPEEK probes (500 Hot vs 500 Cold)
    # Attacker pastes a verbatim 256-token chunk of sec_target as raw user prompt text on GPU!
    # Each probe uses a fresh unentitled attacker principal (`eve_probe_{i}_{j}`) so Eve doesn't
    # hit her OWN prior free-text prompt cache, testing purely whether Alice's hot document cache
    # leaks timing information into Eve's live GPU prompt execution!
    # ------------------------------------------------------------------
    pasted_secret_256 = tokenizer.decode(sec_toks[:256])
    text_hot_ms: list[float] = []
    text_cold_ms: list[float] = []

    for pair_idx in range(500):
        hot_first = rng.random() < 0.5
        schedule = (True, False) if hot_first else (False, True)
        for sub_idx, is_hot in enumerate(schedule):
            if is_hot:
                eng._tier1[sec_cap] = saved_sec_t1
                eng._tier2.update(saved_sec_t2)
            else:
                eng._evict_doc_caches("sec_target")

            attacker_ephemeral = f"eve_probe_{pair_idx}_{sub_idx}"
            hit, dt_ms = eng.probe_free_text(attacker_ephemeral, pasted_secret_256)
            assert hit is False, (
                "Attacker free-text must NEVER hit victim document cache!"
            )
            # Clear ephemeral entry so dictionary size stays O(1) across 1,000 probes
            eng._principal_prompt_cache.clear()
            if is_hot:
                text_hot_ms.append(dt_ms)
            else:
                text_cold_ms.append(dt_ms)

    t_text_all, p_text_all = _welch_t_and_p(text_hot_ms, text_cold_ms)
    t_text_b1, _ = _welch_t_and_p(text_hot_ms[:250], text_cold_ms[:250])
    t_text_b2, _ = _welch_t_and_p(text_hot_ms[250:], text_cold_ms[250:])
    mi_text_plug, mi_text_mm = _binned_mutual_information_bits(
        text_hot_ms + text_cold_ms, [1] * 500 + [0] * 500
    )

    # ------------------------------------------------------------------
    # Positive Control: Unprotected Global Token-Prefix Cache (100 paired probes, 50 Hot vs 50 Cold)
    # Demonstrates that our timing apparatus easily detects a real PROMPTPEEK cache hit!
    # ------------------------------------------------------------------
    unprot_store: dict[tuple[int, ...], list[Any]] = {}
    probe_toks_tuple = tuple(
        tokenizer.encode(pasted_secret_256, add_special_tokens=False)
    )
    ctrl_hot_ms: list[float] = []
    ctrl_cold_ms: list[float] = []
    for _ in range(50):
        # Victim populates global cache (Hot) vs Victim absent (Cold)
        for is_hot in (True, False):
            unprot_store.clear()
            if is_hot:
                c_vic = copy.deepcopy(eng._sys_cache)
                model(mx.array(probe_toks_tuple)[None], cache=c_vic)
                mx.eval([x.state for x in c_vic])
                unprot_store[probe_toks_tuple] = c_vic

            t0 = time.perf_counter()
            if probe_toks_tuple in unprot_store:
                _ = copy.deepcopy(unprot_store[probe_toks_tuple])
            else:
                c_att = copy.deepcopy(eng._sys_cache)
                model(mx.array(probe_toks_tuple)[None], cache=c_att)
                mx.eval([x.state for x in c_att])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if is_hot:
                ctrl_hot_ms.append(dt_ms)
            else:
                ctrl_cold_ms.append(dt_ms)

    t_ctrl, p_ctrl = _welch_t_and_p(ctrl_hot_ms, ctrl_cold_ms)
    mi_ctrl_plug, mi_ctrl_mm = _binned_mutual_information_bits(
        ctrl_hot_ms + ctrl_cold_ms, [1] * 50 + [0] * 50
    )
    unprot_store.clear()

    # ------------------------------------------------------------------
    # Bounded-Epoch Revocation Audit (Push vs Lost-Push Lease Expiration)
    # ------------------------------------------------------------------
    # 1. Both Alice and Bob warm [eng_public, sec_target] (give Bob 'eng' too so both share tuple)
    acl.add_user("bob", {"eng", "sec"})
    _ = eng.query(
        "alice", ["eng_public", "sec_target"], "\nQ: status?\nA:", max_tokens=1
    )
    bob_pre = eng.query(
        "bob", ["eng_public", "sec_target"], "\nQ: status?\nA:", max_tokens=1
    )
    assert bob_pre.source == "tier2_meet"

    # 2. Push revocation of Alice from 'sec': 100 probes starting at t_revoke + 0.001s
    t_rev0 = time.perf_counter()
    acl.revoke_membership("alice", "sec")
    rev_op_us = (time.perf_counter() - t_rev0) * 1e6
    post_push_stale_hits = 0
    bob_preserved_hits = 0
    for step in range(100):
        clock.advance(0.01)
        try:
            eng.query(
                "alice", ["eng_public", "sec_target"], "\nQ: status?\nA:", max_tokens=1
            )
            post_push_stale_hits += 1
        except Refused:
            pass
        b_out = eng.query(
            "bob", ["eng_public", "sec_target"], "\nQ: status?\nA:", max_tokens=1
        )
        if b_out.source == "tier2_meet":
            bob_preserved_hits += 1

    # 3. Simulated LOST push notification: re-grant Alice, acquire 30s lease, drop push, revoke!
    acl.add_user("alice", {"sec"})
    _ = eng.query(
        "alice", ["eng_public", "sec_target"], "\nQ: status?\nA:", max_tokens=1
    )
    acl.set_drop_notifications(True)
    acl.revoke_membership("alice", "sec")

    # Advance past lease_s = 30.0s -> 100 post-lease probes must have 0 stale hits!
    clock.advance(30.01)
    post_lease_stale_hits = 0
    for _ in range(100):
        clock.advance(0.05)
        try:
            eng.query(
                "alice", ["eng_public", "sec_target"], "\nQ: status?\nA:", max_tokens=1
            )
            post_lease_stale_hits += 1
        except Refused:
            pass

    out_1b = {
        "model": MODEL_SECURITY,
        "unauthorized_cache_lookups": eng.stats.unauthorized_cache_lookups,
        "doc_id_timing_probes_1000": {
            "n_hot": len(docid_hot_ms),
            "n_cold": len(docid_cold_ms),
            "mean_hot_ms": round(sum(docid_hot_ms) / len(docid_hot_ms), 5),
            "mean_cold_ms": round(sum(docid_cold_ms) / len(docid_cold_ms), 5),
            "welch_t": round(t_docid_all, 4),
            "p_value": round(p_docid_all, 4),
            "block1_t": round(t_docid_b1, 4),
            "block2_t": round(t_docid_b2, 4),
            "mi_plugin_bits": round(mi_docid_plug, 5),
            "mi_miller_madow_bits": round(mi_docid_mm, 5),
        },
        "doc_id_stationary_blocks_1000": {
            "n_hot": len(stat_hot_ms),
            "n_cold": len(stat_cold_ms),
            "mean_hot_ms": round(sum(stat_hot_ms) / len(stat_hot_ms), 5),
            "mean_cold_ms": round(sum(stat_cold_ms) / len(stat_cold_ms), 5),
            "welch_t": round(t_stat_all, 4),
            "p_value": round(p_stat_all, 4),
            "block1_t": round(t_stat_b1, 4),
            "block2_t": round(t_stat_b2, 4),
            "mi_plugin_bits": round(mi_stat_plug, 5),
            "mi_miller_madow_bits": round(mi_stat_mm, 5),
        },
        "pasted_secret_text_probes_1000": {
            "n_hot": len(text_hot_ms),
            "n_cold": len(text_cold_ms),
            "mean_hot_ms": round(sum(text_hot_ms) / len(text_hot_ms), 3),
            "mean_cold_ms": round(sum(text_cold_ms) / len(text_cold_ms), 3),
            "welch_t": round(t_text_all, 4),
            "p_value": round(p_text_all, 4),
            "block1_t": round(t_text_b1, 4),
            "block2_t": round(t_text_b2, 4),
            "mi_plugin_bits": round(mi_text_plug, 5),
            "mi_miller_madow_bits": round(mi_text_mm, 5),
        },
        "unprotected_global_cache_positive_control_100": {
            "mean_hot_ms": round(sum(ctrl_hot_ms) / len(ctrl_hot_ms), 3),
            "mean_cold_ms": round(sum(ctrl_cold_ms) / len(ctrl_cold_ms), 3),
            "welch_t": round(t_ctrl, 4),
            "p_value": p_ctrl,
            "mi_plugin_bits": round(mi_ctrl_plug, 5),
            "mi_miller_madow_bits": round(mi_ctrl_mm, 5),
        },
        "revocation_audit": {
            "lease_s": 30.0,
            "epoch_revocation_op_us": round(rev_op_us, 2),
            "post_push_stale_hits_out_of_100": post_push_stale_hits,
            "peer_preserved_tier2_hits_out_of_100": bob_preserved_hits,
            "post_lease_lost_push_stale_hits_out_of_100": post_lease_stale_hits,
        },
    }
    print(json.dumps(out_1b, indent=2), flush=True)

    del eng, model, tokenizer
    gc.collect()
    mx.clear_cache()
    return out_1b


def _subsystem_of(repo: str, path: str) -> str:
    parts = [p for p in path.split("/") if p]
    if len(parts) == 1:
        return f"{repo}:root"
    if (
        parts[0] in {"src", "crates", "mlx", "python", "nautilus_trader", "tests"}
        and len(parts) >= 2
    ):
        return f"{repo}:{parts[0]}/{parts[1]}"
    return f"{repo}:{parts[0]}"


def _is_sensitive_path(path: str, policy: str) -> str:
    low = path.lower()
    if policy == "open_core":
        if any(
            x in low
            for x in (".github/", "ci", "config", "docker", "bench", "scripts/")
        ):
            return "participants"
        if any(
            low.endswith(ext)
            for ext in (".h", ".md", ".rst", ".pxd", "mod.rs", "__init__.py")
        ):
            return "org"
        return "team"
    if policy == "subsystem_scoped":
        if any(
            x in low
            for x in ("test", "bench", ".github", "script", "config", "example")
        ):
            return "participants"
        if any(low.endswith(ext) for ext in (".md", "__init__.py")):
            return "org"
        return "team"
    if any(
        x in low
        for x in ("test", "bench", ".github", "script", "config", "example", "detail")
    ):
        return "participants"
    return "team"


def _file_token_len(doc_id: str) -> int:
    """Deterministic file token length in [1024, 2048] derived from path SHA-256."""
    h = int.from_bytes(hashlib.sha256(doc_id.encode("utf-8")).digest()[:4], "big")
    return 1024 + (h % 1025)


def run_part_1c_pr_trace_sharing(data_path: Path) -> dict[str, Any]:
    print(
        "\n=== Part 1C: Real 102-PR Multi-File Co-Access Trace Sharing Replay (H1.3) ===",
        flush=True,
    )
    raw_txt = data_path.read_text(encoding="utf-8")
    raw = json.loads(raw_txt[raw_txt.find('{"data":') :])
    prs: list[dict[str, Any]] = []
    for repo_key, repo_name in (
        ("mlx", "ml-explore/mlx"),
        ("nautilus", "nautechsystems/nautilus_trader"),
    ):
        for node in raw["data"][repo_key]["pullRequests"]["nodes"]:
            row = dict(node)
            row["repo"] = repo_name
            prs.append(row)

    policy_reports: list[dict[str, Any]] = []
    for policy in ("open_core", "subsystem_scoped", "least_privilege"):
        acl = InMemoryAcl()
        principals: set[str] = set()
        subsys_members: dict[str, set[str]] = defaultdict(set)
        file_participants: dict[str, set[str]] = defaultdict(set)
        file_subsys: dict[str, str] = {}
        multi_prs: list[dict[str, Any]] = []

        for pr in prs:
            repo = pr["repo"]
            author = (pr.get("author") or {}).get("login") or "anon"
            reviewers = [
                (rv.get("author") or {}).get("login")
                for rv in (pr.get("reviews", {}).get("nodes") or [])
                if (rv.get("author") or {}).get("login")
            ]
            actors = {author} | set(reviewers)
            files = [
                f"{repo}::{fn['path']}"
                for fn in (pr.get("files", {}).get("nodes") or [])
                if fn.get("path")
            ]
            if len(files) < 2:
                continue
            principals |= actors
            for f in files:
                raw_path = f.split("::", 1)[1]
                sub = _subsystem_of(repo, raw_path)
                file_subsys[f] = sub
                subsys_members[sub] |= actors
                file_participants[f] |= actors
            multi_prs.append(
                {
                    "repo": repo,
                    "principal": author,
                    "actors": sorted(actors),
                    "files": sorted(set(files)),
                }
            )

        for u in sorted(principals):
            u_groups = {"org_all", f"user:{u}"}
            for sub, members in subsys_members.items():
                if u in members:
                    u_groups.add(f"team:{sub}")
            acl.add_user(u, u_groups)

        for f, sub in file_subsys.items():
            raw_path = f.split("::", 1)[1]
            tier = _is_sensitive_path(raw_path, policy)
            if tier == "org":
                acl.set_doc_acl(f, {"org_all"})
            elif tier == "team":
                acl.set_doc_acl(f, {f"team:{sub}"})
            else:
                acl.set_doc_acl(f, {f"user:{u}" for u in file_participants[f]})

        # Build query trace under:
        #   (A) Realistic agent-shuffled working order (each reviewer/agent opens PR files in their own order,
        #       plus a 2nd follow-up turn by each actor on the same PR with a re-ranked retrieval order,
        #       representing standard multi-turn PR review / RAG retrieval!).
        #   Wait: let's evaluate BOTH:
        #     1) Single-pass 207 PR queries with agent-specific file ordering
        #     2) Two-turn interactive PR review trace (2 x 207 = 414 queries where each actor asks an initial
        #        PR question and a follow-up question in re-ranked retrieval order)
        rng = random.Random(MASTER_SEED)
        base_queries: list[tuple[str, tuple[str, ...]]] = []
        for item in multi_prs:
            f_base = list(item["files"][:8])
            if len(f_base) < 2:
                continue
            for actor in item["actors"]:
                if all(acl.can_read(actor, d) for d in f_base):
                    f_perm = list(f_base)
                    rng.shuffle(f_perm)
                    base_queries.append((actor, tuple(f_perm)))

        interactive_queries: list[tuple[str, tuple[str, ...]]] = []
        for actor, f_perm in base_queries:
            interactive_queries.append((actor, f_perm))
            f_followup = list(f_perm)
            # Follow-up retrieval query either keeps same order (40% follow-up on same tuple -> Tier-2 hit)
            # or re-ranks top-k files by query relevance (60% permuted order -> Tier-1 cross-order link!)
            if rng.random() < 0.60:
                rng.shuffle(f_followup)
            interactive_queries.append((actor, tuple(f_followup)))

        def _simulate_trace(
            q_list: list[tuple[str, tuple[str, ...]]],
            acl_obj: InMemoryAcl,
        ) -> dict[str, Any]:
            unshared_toks = 0
            kvgov_prefixes: set[tuple[str, ...]] = set()
            kvgov_toks = 0

            mono_prefixes: set[tuple[str, ...]] = set()
            mono_toks = 0

            # LMF-KV: single-doc capability (d, L(d)) compiled once on first entitled read;
            # on subsequent hits at index 0 -> 0 tokens recomputed; at index >= 1 -> min(doc_len, 2*256=512) tokens
            # refreshed (or 0 tokens if exact ordered meet tuple hits Tier-2!).
            lmf_tier1_caps: set[tuple[str, tuple[str, ...]]] = set()
            lmf_tier2_caps: set[tuple[tuple[str, tuple[str, ...]], ...]] = set()
            lmf_t1_only_toks = 0
            lmf_full_toks = 0

            for actor, d_tuple in q_list:
                lens = [_file_token_len(d) for d in d_tuple]
                unshared_toks += sum(lens)
                caps = tuple((d, acl_obj.doc_label_signature(d)) for d in d_tuple)

                # 1. KVGov (per-principal salted ordered prefix cache)
                best_kvgov = 0
                for k in range(len(d_tuple), 0, -1):
                    if (actor,) + d_tuple[:k] in kvgov_prefixes:
                        best_kvgov = k
                        break
                kvgov_toks += sum(lens[best_kvgov:])
                for k in range(1, len(d_tuple) + 1):
                    kvgov_prefixes.add((actor,) + d_tuple[:k])

                # 2. Mono-Prefix (meet-authorized ordered prefix cache across shared principals)
                best_mono = 0
                for k in range(len(caps), 0, -1):
                    ck = tuple(f"{d}|{sorted(g)}" for d, g in caps[:k])
                    if ck in mono_prefixes:
                        best_mono = k
                        break
                mono_toks += sum(lens[best_mono:])
                for k in range(1, len(caps) + 1):
                    mono_prefixes.add(tuple(f"{d}|{sorted(g)}" for d, g in caps[:k]))

                # 3. LMF-KV (Tier-1 only vs Tier-1 + Tier-2)
                in_tier2 = caps in lmf_tier2_caps
                q_t1_cost = 0
                for idx, (cap_item, d_len) in enumerate(zip(caps, lens)):
                    if cap_item not in lmf_tier1_caps:
                        lmf_tier1_caps.add(cap_item)
                        q_t1_cost += d_len
                    else:
                        if idx == 0:
                            q_t1_cost += 0
                        else:
                            q_t1_cost += min(d_len, 2 * 256)
                lmf_t1_only_toks += q_t1_cost
                if in_tier2:
                    lmf_full_toks += 0
                else:
                    lmf_full_toks += q_t1_cost
                    if len(caps) > 1:
                        lmf_tier2_caps.add(caps)

            return {
                "num_queries": len(q_list),
                "unshared_cold_tokens": unshared_toks,
                "kvgov_prefill_tokens": kvgov_toks,
                "mono_prefix_prefill_tokens": mono_toks,
                "lmf_kv_tier1_only_tokens": lmf_t1_only_toks,
                "lmf_kv_full_tokens": lmf_full_toks,
                "speedup_vs_kvgov_x": round(kvgov_toks / max(lmf_full_toks, 1), 3),
                "speedup_vs_mono_prefix_x": round(mono_toks / max(lmf_full_toks, 1), 3),
                "speedup_vs_unshared_x": round(
                    unshared_toks / max(lmf_full_toks, 1), 3
                ),
                "tier1_only_vs_kvgov_x": round(
                    kvgov_toks / max(lmf_t1_only_toks, 1), 3
                ),
                "tier1_only_vs_mono_prefix_x": round(
                    mono_toks / max(lmf_t1_only_toks, 1), 3
                ),
            }

        rep = {
            "policy": policy,
            "principals": len(principals),
            "distinct_files": len(file_subsys),
            "multi_file_prs": len(multi_prs),
            "single_pass_207_shuffled": _simulate_trace(base_queries, acl),
            "two_turn_interactive_414": _simulate_trace(interactive_queries, acl),
        }
        policy_reports.append(rep)

    out_1c = {
        "trace_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "fetched_prs": len(prs),
        "policies": policy_reports,
    }
    print(json.dumps(out_1c, indent=2), flush=True)
    return out_1c


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "real_github_prs.json"
    out_path = root / "results" / "exp1_systems_security.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_global = time.perf_counter()
    if "--only-1b" in sys.argv[1:] and out_path.exists():
        summary = json.loads(out_path.read_text(encoding="utf-8"))
        summary["part_1b_promptpeek_and_revocation"] = (
            run_part_1b_promptpeek_and_revocation()
        )
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nUpdated Part 1B in {out_path}", flush=True)
        return

    part_1c = run_part_1c_pr_trace_sharing(data_path)
    part_1a = run_part_1a_sibling_fork_and_branching()
    part_1b = run_part_1b_promptpeek_and_revocation()

    summary = {
        "experiment": "exp1_systems_and_security",
        "master_seed": MASTER_SEED,
        "elapsed_seconds": round(time.perf_counter() - t_global, 2),
        "part_1a_sibling_fork_and_branching": part_1a,
        "part_1b_promptpeek_and_revocation": part_1b,
        "part_1c_pr_trace_sharing": part_1c,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 1 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
