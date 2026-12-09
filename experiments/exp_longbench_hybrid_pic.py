"""Experiment 2: Public LongBench Multi-Hop QA (2WikiMultihopQA & MuSiQue) Evaluation
Across Pure-Transformer Control (Qwen3-4B) and 3:1 Hybrids (Qwen3.5-4B & Qwen3.5-9B),
with Paired Bootstrap 95% CIs, CacheBlend/EPIC/FusionRAG/Marconi Baselines, and Pareto Sweeps.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import string
import time
import zipfile
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm import load

from lmf_kv import InMemoryAcl, LmfKvHybridEngine, PrefixBaselineEngine

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Official LongBench extractive QA prompt with Qwen3 / Qwen3.5 thinking disabled
SYS_PREFIX = (
    "<|im_start|>system\n"
    "Answer the question based on the given passages. Only give me the answer "
    "using the exact words from the passages and do not output any other words.<|im_end|>\n"
    "<|im_start|>user\nThe following are given passages.\n\n"
)


def format_query_suffix(question: str) -> str:
    return (
        "\nAnswer the question based on the given passages. Only give me the answer "
        "and do not output any other words.\n"
        f"Question: {question.strip()}\n"
        "Answer:<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def normalize_answer(s: str) -> str:
    """Official LongBench / HotpotQA / 2WikiMQA / MuSiQue answer normalizer."""
    # Strip any trailing special tokens or newlines
    s = s.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
    if "\n" in s:
        s = s.splitlines()[0].strip()

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def qa_f1_single(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not truth_tokens:
        return 1.0
    if not pred_tokens or not truth_tokens:
        return 0.0
    common = collections.Counter(pred_tokens) & collections.Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def qa_f1_max(prediction: str, answers: list[str]) -> float:
    return max((qa_f1_single(prediction, gt) for gt in answers), default=0.0)


def bootstrap_ci_95(
    scores: list[float], n_boot: int = 10000, seed: int = 20261208
) -> tuple[float, float, float]:
    arr = np.asarray(scores, dtype=np.float64) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(lo), 2), round(float(hi), 2)


def paired_bootstrap_diff_ci(
    scores_a: list[float],
    scores_b: list[float],
    n_boot: int = 10000,
    seed: int = 20261208,
) -> tuple[float, float, float]:
    diff = (np.asarray(scores_a) - np.asarray(scores_b)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(diff.mean()), 2), round(float(lo), 2), round(float(hi), 2)


def kl_and_jsd_from_logits(
    ref_logits: mx.array, approx_logits: mx.array
) -> tuple[float, float, float]:
    """Return ``(kl_p_q, jsd_nats, ref_entropy_nats)`` on the first generated token."""
    p_log = ref_logits[0, -1].astype(mx.float32)
    q_log = approx_logits[0, -1].astype(mx.float32)
    p_log = p_log - mx.logsumexp(p_log, keepdims=True)
    q_log = q_log - mx.logsumexp(q_log, keepdims=True)
    p = mx.exp(p_log)
    q = mx.exp(q_log)
    kl_pq = mx.sum(p * (p_log - q_log))
    ent_p = -mx.sum(p * p_log)
    # Log-domain midpoint log((p + q) / 2) = logaddexp(p_log, q_log) - log(2)
    m_log = mx.logaddexp(p_log, q_log) - float(np.log(2.0))
    jsd = 0.5 * mx.sum(p * (p_log - m_log)) + 0.5 * mx.sum(q * (q_log - m_log))
    mx.eval(kl_pq, ent_p, jsd)
    return (
        max(0.0, float(kl_pq.item())),
        max(0.0, float(jsd.item())),
        max(0.0, float(ent_p.item())),
    )


def kl_from_logits(ref_logits: mx.array, approx_logits: mx.array) -> float:
    return kl_and_jsd_from_logits(ref_logits, approx_logits)[0]


def split_position_neutral_passages(context: str) -> list[str]:
    """Split LongBench multi-passage context and strip ordinal header numbers."""
    raw_parts = re.split(r"Passage\s+\d+:\s*\n?", context)
    out: list[str] = []
    for p in raw_parts:
        ps = p.strip()
        if ps:
            out.append(f"[Passage]\n{ps}\n\n")
    return out


def load_longbench_subset(
    dataset_name: str,
    limit: int,
    *,
    max_chars: int | None = None,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--THUDM--LongBench/snapshots/*/data.zip"
    )
    zp = max(glob.glob(pattern))
    with zipfile.ZipFile(zp) as zf:
        lines = (
            zf.read(f"data/{dataset_name}.jsonl").decode("utf-8").strip().splitlines()
        )
    rows = [json.loads(line) for line in lines]
    valid = []
    for i, r in enumerate(rows):
        if max_chars is not None and len(r["context"]) > max_chars:
            continue
        ps = split_position_neutral_passages(r["context"])
        if len(ps) >= 2:
            valid.append(
                {
                    "orig_idx": i,
                    "id": r.get("_id", f"{dataset_name}_{i}"),
                    "question": r["input"],
                    "answers": list(r["answers"]),
                    "passages": ps,
                }
            )
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(len(valid))[:limit]
    items = []
    for idx in chosen:
        ex = valid[int(idx)]
        # Deterministic per-example permutation so gold passages appear across relocated slots
        perm = [int(x) for x in rng.permutation(len(ex["passages"]))]
        items.append(
            {
                **ex,
                "permuted_passages": [ex["passages"][p] for p in perm],
            }
        )
    return items


def evaluate_model_on_dataset(
    model: Any,
    tok: Any,
    model_label: str,
    is_hybrid: bool,
    dataset_name: str,
    items: list[dict[str, Any]],
    *,
    run_sweep: bool = False,
    run_stride512_sweep: bool = False,
) -> dict[str, Any]:
    print(
        f"\n=== [{model_label}] Dataset={dataset_name} (N={len(items)}, hybrid={is_hybrid}) ===",
        flush=True,
    )
    max_gen_tokens = 24

    if is_hybrid:
        arm_specs: list[tuple[str, str, int, str, float]] = [
            # (arm_name, runner_type, page_size, gdn_storage, refresh_ratio)
            ("Full-Prefill", "full_prefill", 256, "none", 1.0),
            ("Prefix-Only (d0 hit)", "prefix_d0", 256, "none", 0.9),
            ("Zero-Refresh", "zero", 256, "lowrank_int8", 0.0),
            ("EPIC-LegoLink (32 tok)", "boundary", 256, "lowrank_int8", 0.0),
            ("CacheBlend-NoGDN (15%)", "cacheblend_no_gdn", 256, "lowrank_int8", 0.15),
            ("CacheBlend-GDN (15%)", "cacheblend", 256, "lowrank_int8", 0.15),
            ("QuerySelect-NoGDN (15%)", "no_gdn_prop", 256, "lowrank_int8", 0.15),
            ("QuerySelect-GDN (15%)", "full", 256, "lowrank_int8", 0.15),
        ]
    else:
        arm_specs = [
            ("Full-Prefill", "full_prefill", 256, "dense", 1.0),
            ("Prefix-Only (d0 hit)", "prefix_d0", 256, "dense", 0.9),
            ("Zero-Refresh", "zero", 256, "dense", 0.0),
            ("EPIC-LegoLink (32 tok)", "boundary", 256, "dense", 0.0),
            ("CacheBlend-Token (15%)", "cacheblend_token", 256, "dense", 0.15),
            ("CacheBlend-Page (15%)", "cacheblend", 256, "dense", 0.15),
            ("QuerySelect-Page (15%)", "full", 256, "dense", 0.15),
        ]

    # Per-arm accumulators
    arm_f1s: dict[str, list[float]] = {a[0]: [] for a in arm_specs}
    arm_agree_f1s: dict[str, list[float]] = {a[0]: [] for a in arm_specs}
    arm_ttfts: dict[str, list[float]] = {a[0]: [] for a in arm_specs}
    arm_kls: dict[str, list[float]] = {a[0]: [] for a in arm_specs}
    arm_jsds: dict[str, list[float]] = {a[0]: [] for a in arm_specs}
    arm_recomp_frac: dict[str, list[float]] = {a[0]: [] for a in arm_specs}
    arm_kv_bytes: dict[str, int] = {a[0]: 0 for a in arm_specs}
    arm_gdn_bytes: dict[str, int] = {a[0]: 0 for a in arm_specs}
    arm_doc_toks: dict[str, int] = {a[0]: 0 for a in arm_specs}
    full_entropies: list[float] = []

    sweep_n = min(50, len(items))
    ratios = [0.0, 0.08, 0.15, 0.25, 0.35, 0.50]
    sw256_f1: dict[float, list[float]] = {r: [] for r in ratios}
    sw256_ttft: dict[float, list[float]] = {r: [] for r in ratios}
    sw256_rec: dict[float, list[float]] = {r: [] for r in ratios}

    # Build reusable baselines & group modular arms by (page_size, gdn_storage) so each item compiles ONCE per storage layout!
    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})

    eng_full = PrefixBaselineEngine(
        model,
        tok,
        acl,
        system_prefix=SYS_PREFIX,
        per_principal_salt=True,
        max_entries=0,
        store_new_prefixes=False,
    )
    eng_pref = PrefixBaselineEngine(
        model,
        tok,
        acl,
        system_prefix=SYS_PREFIX,
        per_principal_salt=False,
        max_entries=4,
        store_new_prefixes=False,
    )

    modular_groups: dict[tuple[int, str], list[tuple[str, str, float]]] = {}
    for arm_name, rtype, p_sz, g_st, r_rat in arm_specs:
        if rtype not in ("full_prefill", "prefix_d0"):
            modular_groups.setdefault((p_sz, g_st), []).append((arm_name, rtype, r_rat))

    mod_engines: dict[tuple[int, str], LmfKvHybridEngine] = {}
    for p_sz, g_st in modular_groups:
        mod_engines[(p_sz, g_st)] = LmfKvHybridEngine(
            model,
            tok,
            acl,
            system_prefix=SYS_PREFIX,
            page_size=p_sz,
            refresh_ratio=0.15,
            boundary_tokens=32,
            gdn_storage=g_st,  # type: ignore[arg-type]
            lowrank_r=16,
            active_threshold=0.01,
            enable_tier2=False,
        )

    # Warmup GPU kernels once across baseline and modular engines
    acl.set_doc_acl("warm_d", {"g0"})
    acl.set_doc_acl("warm_d2", {"g0"})
    eng_full.put_document("warm_d", "[Passage]\nWarmup passage.\n\n")
    _ = eng_full.query("u0", ["warm_d"], format_query_suffix("Warmup?"), max_tokens=2)
    eng_full._docs.clear()
    for eng_w in mod_engines.values():
        eng_w.put_document("warm_d", "[Passage]\nWarmup passage one.\n\n")
        eng_w.put_document("warm_d2", "[Passage]\nWarmup passage two.\n\n")
        _ = eng_w.query(
            "u0",
            ["warm_d", "warm_d2"],
            format_query_suffix("Warmup?"),
            mode="full",
            max_tokens=1,
        )
        if not is_hybrid:
            _ = eng_w.query(
                "u0",
                ["warm_d", "warm_d2"],
                format_query_suffix("Warmup?"),
                mode="cacheblend_token",
                max_tokens=1,
            )
        eng_w._tier1.clear()
        eng_w._docs.clear()
    mx.clear_cache()

    t_ds = time.time()
    for q_idx, ex in enumerate(items):
        ps = ex["permuted_passages"]
        dids = [f"q{q_idx}_p{i}" for i in range(len(ps))]
        q_suf = format_query_suffix(ex["question"])
        for did, txt in zip(dids, ps):
            acl.set_doc_acl(did, {"g0"})
            eng_full.put_document(did, txt)
            eng_pref.put_document(did, txt)

        # 1. Full-Prefill oracle
        out_full = eng_full.query(
            "u0", dids, q_suf, max_tokens=max_gen_tokens, return_logits=True
        )
        assert out_full.final_logits is not None
        ref_logits = out_full.final_logits
        full_pred = out_full.answer_text
        _, _, ent_ref = kl_and_jsd_from_logits(ref_logits, ref_logits)
        full_entropies.append(ent_ref)
        arm_f1s["Full-Prefill"].append(qa_f1_max(full_pred, ex["answers"]))
        arm_agree_f1s["Full-Prefill"].append(1.0)
        arm_ttfts["Full-Prefill"].append(out_full.ttft_ms)
        arm_kls["Full-Prefill"].append(0.0)
        arm_jsds["Full-Prefill"].append(0.0)
        arm_recomp_frac["Full-Prefill"].append(1.0)
        arm_doc_toks["Full-Prefill"] += out_full.doc_tokens_total

        # 2. Prefix-Only (exact-prefix hit on sys + d_0)
        p_arm_name = "Prefix-Only (d0 hit)"
        eng_pref._prefix_store.clear()
        eng_pref.prewarm_document("u0", dids[0])
        out_pref = eng_pref.query(
            "u0", dids, q_suf, max_tokens=max_gen_tokens, return_logits=True
        )
        assert out_pref.final_logits is not None
        kl_p, jsd_p, _ = kl_and_jsd_from_logits(ref_logits, out_pref.final_logits)
        arm_f1s[p_arm_name].append(qa_f1_max(out_pref.answer_text, ex["answers"]))
        arm_agree_f1s[p_arm_name].append(qa_f1_single(out_pref.answer_text, full_pred))
        arm_ttfts[p_arm_name].append(out_pref.ttft_ms)
        arm_kls[p_arm_name].append(kl_p)
        arm_jsds[p_arm_name].append(jsd_p)
        arm_recomp_frac[p_arm_name].append(
            out_pref.doc_tokens_recomputed / max(out_pref.doc_tokens_total, 1)
        )
        arm_doc_toks[p_arm_name] += out_pref.doc_tokens_total
        eng_pref._prefix_store.clear()
        eng_full._docs.clear()
        eng_pref._docs.clear()

        # 3. Modular PIC arms (prewarm each passage once per (page_size, gdn_storage) engine)
        for (p_sz, g_st), sub_arms in modular_groups.items():
            eng_m = mod_engines[(p_sz, g_st)]
            for did, txt in zip(dids, ps):
                eng_m.put_document(did, txt)
                eng_m.prewarm_document("u0", did)
            kv_b = eng_m.tier1_kv_nbytes
            gdn_b = eng_m.tier1_gdn_nbytes

            for arm_name, rtype, r_rat in sub_arms:
                eng_m.refresh_ratio = r_rat if r_rat > 0.0 else None
                if rtype in ("zero", "boundary"):
                    eng_m.refresh_ratio = None
                out_m = eng_m.query(
                    "u0",
                    dids,
                    q_suf,
                    mode=rtype,  # type: ignore[arg-type]
                    max_tokens=max_gen_tokens,
                    return_logits=True,
                )
                assert out_m.final_logits is not None
                kl_m, jsd_m, _ = kl_and_jsd_from_logits(ref_logits, out_m.final_logits)
                arm_f1s[arm_name].append(qa_f1_max(out_m.answer_text, ex["answers"]))
                arm_agree_f1s[arm_name].append(
                    qa_f1_single(out_m.answer_text, full_pred)
                )
                arm_ttfts[arm_name].append(out_m.ttft_ms)
                arm_kls[arm_name].append(kl_m)
                arm_jsds[arm_name].append(jsd_m)
                arm_recomp_frac[arm_name].append(
                    out_m.doc_tokens_recomputed / max(out_m.doc_tokens_total, 1)
                )
                arm_kv_bytes[arm_name] += kv_b
                arm_gdn_bytes[arm_name] += gdn_b
                arm_doc_toks[arm_name] += out_m.doc_tokens_total

            # Reuse already-compiled p=256 artifacts (and reuse r=0.0 & r=0.15 already measured above!)
            if run_sweep and p_sz == 256 and q_idx < sweep_n:
                qs_arm_15 = (
                    "QuerySelect-GDN (15%)" if is_hybrid else "QuerySelect-Page (15%)"
                )
                for r in ratios:
                    if r == 0.0:
                        sw256_f1[r].append(arm_f1s["Zero-Refresh"][-1])
                        sw256_ttft[r].append(arm_ttfts["Zero-Refresh"][-1])
                        sw256_rec[r].append(arm_recomp_frac["Zero-Refresh"][-1])
                    elif r == 0.15:
                        sw256_f1[r].append(arm_f1s[qs_arm_15][-1])
                        sw256_ttft[r].append(arm_ttfts[qs_arm_15][-1])
                        sw256_rec[r].append(arm_recomp_frac[qs_arm_15][-1])
                    else:
                        eng_m.refresh_ratio = r
                        out_s = eng_m.query(
                            "u0", dids, q_suf, mode="full", max_tokens=max_gen_tokens
                        )
                        sw256_f1[r].append(qa_f1_max(out_s.answer_text, ex["answers"]))
                        sw256_ttft[r].append(out_s.ttft_ms)
                        sw256_rec[r].append(
                            out_s.doc_tokens_recomputed / max(out_s.doc_tokens_total, 1)
                        )
                        del out_s
                        mx.clear_cache()

            eng_m._tier1.clear()
            eng_m._docs.clear()
            mx.clear_cache()

        if (q_idx + 1) % 20 == 0 or (q_idx + 1) == len(items):
            key_arm = "QuerySelect-GDN (15%)" if is_hybrid else "QuerySelect-Page (15%)"
            print(
                f"  [{q_idx + 1:3d}/{len(items)}] Full F1={100 * np.mean(arm_f1s['Full-Prefill']):.1f}% "
                f"({np.mean(arm_ttfts['Full-Prefill']):.0f}ms) | "
                f"Zero F1={100 * np.mean(arm_f1s['Zero-Refresh']):.1f}% | "
                f"{key_arm} F1={100 * np.mean(arm_f1s[key_arm]):.1f}% "
                f"({np.mean(arm_ttfts[key_arm]):.0f}ms) [{time.time() - t_ds:.0f}s]",
                flush=True,
            )

    full_ttft_mean = float(np.mean(arm_ttfts["Full-Prefill"]))
    p_arm_name = "Prefix-Only (d0 hit)"
    pref_ttft_mean = float(np.mean(arm_ttfts[p_arm_name]))

    summary_arms: dict[str, Any] = {}
    for arm_name, _, p_sz, g_st, _ in arm_specs:
        f1_mean, f1_lo, f1_hi = bootstrap_ci_95(arm_f1s[arm_name])
        ag_mean, ag_lo, ag_hi = bootstrap_ci_95(arm_agree_f1s[arm_name])
        diff_full, diff_lo, diff_hi = paired_bootstrap_diff_ci(
            arm_f1s[arm_name], arm_f1s["Full-Prefill"]
        )
        ttft_m = float(np.mean(arm_ttfts[arm_name]))
        ttft_p50 = float(np.median(arm_ttfts[arm_name]))
        toks_k = max(arm_doc_toks[arm_name] / 1000.0, 1e-6)
        kv_mb_1k = (arm_kv_bytes[arm_name] / (1024.0**2)) / toks_k
        gdn_mb_1k = (arm_gdn_bytes[arm_name] / (1024.0**2)) / toks_k
        summary_arms[arm_name] = {
            "page_size": p_sz,
            "gdn_storage": g_st,
            "f1_mean": f1_mean,
            "f1_ci95": [f1_lo, f1_hi],
            "full_agree_f1_mean": ag_mean,
            "full_agree_f1_ci95": [ag_lo, ag_hi],
            "f1_diff_vs_full": diff_full,
            "f1_diff_vs_full_ci95": [diff_lo, diff_hi],
            "first_tok_kl_mean": round(float(np.mean(arm_kls[arm_name])), 4),
            "first_tok_kl_median": round(float(np.median(arm_kls[arm_name])), 4),
            "first_tok_jsd_mean": round(float(np.mean(arm_jsds[arm_name])), 4),
            "ttft_mean_ms": round(ttft_m, 1),
            "ttft_median_ms": round(ttft_p50, 1),
            "speedup_vs_full": round(full_ttft_mean / max(ttft_m, 1e-3), 2),
            "speedup_vs_prefix_d0": round(pref_ttft_mean / max(ttft_m, 1e-3), 2),
            "recomputed_doc_tok_frac": round(
                float(np.mean(arm_recomp_frac[arm_name])), 3
            ),
            "kv_mb_per_1k_tok": round(kv_mb_1k, 2),
            "gdn_mb_per_1k_tok": round(gdn_mb_1k, 2),
            "gdn_to_kv_ratio": round(
                arm_gdn_bytes[arm_name] / max(arm_kv_bytes[arm_name], 1), 3
            )
            if arm_kv_bytes[arm_name] > 0
            else 0.0,
        }

    # Explicit paired bootstrap 95% CIs on key pairwise contrasts
    paired_comparisons: dict[str, dict[str, Any]] = {}
    if is_hybrid:
        pair_specs = [
            ("epic_minus_zero", "EPIC-LegoLink (32 tok)", "Zero-Refresh"),
            (
                "qs_gdn_minus_qs_nogdn",
                "QuerySelect-GDN (15%)",
                "QuerySelect-NoGDN (15%)",
            ),
            (
                "cb_gdn_minus_cb_nogdn",
                "CacheBlend-GDN (15%)",
                "CacheBlend-NoGDN (15%)",
            ),
            (
                "qs_gdn_minus_cb_gdn",
                "QuerySelect-GDN (15%)",
                "CacheBlend-GDN (15%)",
            ),
            (
                "qs_nogdn_minus_cb_nogdn",
                "QuerySelect-NoGDN (15%)",
                "CacheBlend-NoGDN (15%)",
            ),
        ]
    else:
        pair_specs = [
            ("epic_minus_zero", "EPIC-LegoLink (32 tok)", "Zero-Refresh"),
            (
                "cb_token_minus_cb_page",
                "CacheBlend-Token (15%)",
                "CacheBlend-Page (15%)",
            ),
            (
                "qs_page_minus_cb_page",
                "QuerySelect-Page (15%)",
                "CacheBlend-Page (15%)",
            ),
            (
                "qs_page_minus_cb_token",
                "QuerySelect-Page (15%)",
                "CacheBlend-Token (15%)",
            ),
        ]
    for p_key, a_name, b_name in pair_specs:
        dm, dlo, dhi = paired_bootstrap_diff_ci(arm_f1s[a_name], arm_f1s[b_name])
        am, alo, ahi = paired_bootstrap_diff_ci(
            arm_agree_f1s[a_name], arm_agree_f1s[b_name]
        )
        paired_comparisons[p_key] = {
            "arm_a": a_name,
            "arm_b": b_name,
            "f1_diff_mean": dm,
            "f1_diff_ci95": [dlo, dhi],
            "agree_f1_diff_mean": am,
            "agree_f1_diff_ci95": [alo, ahi],
        }

    # Optional refresh-ratio sweep on the first sweep_n items
    sweep_results: list[dict[str, Any]] = []
    if run_sweep:
        sweep_items = items[:sweep_n]
        base_full_sub = float(np.mean(arm_ttfts["Full-Prefill"][:sweep_n]))
        base_pref_sub = float(np.mean(arm_ttfts[p_arm_name][:sweep_n]))
        full_f1_sub = float(np.mean(arm_f1s["Full-Prefill"][:sweep_n]) * 100.0)
        for r in ratios:
            fm, flo, fhi = bootstrap_ci_95(sw256_f1[r])
            tm = float(np.mean(sw256_ttft[r]))
            row_s = {
                "page_size": 256,
                "target_refresh_ratio": r,
                "actual_recomp_frac": round(float(np.mean(sw256_rec[r])), 3),
                "f1_mean": fm,
                "f1_ci95": [flo, fhi],
                "full_f1_matched_subset": round(full_f1_sub, 2),
                "recovery_pct_of_full": round(100.0 * fm / max(full_f1_sub, 1e-6), 1),
                "ttft_mean_ms": round(tm, 1),
                "speedup_vs_full": round(base_full_sub / max(tm, 1e-3), 2),
                "speedup_vs_prefix_d0": round(base_pref_sub / max(tm, 1e-3), 2),
            }
            sweep_results.append(row_s)
            print(
                f"    p=256 r={r:.2f} (act={row_s['actual_recomp_frac']:.2f}): "
                f"F1={fm:.2f}% ({row_s['recovery_pct_of_full']:.1f}% rec) [{flo:.1f}, {fhi:.1f}], TTFT={tm:.0f}ms "
                f"({row_s['speedup_vs_full']:.2f}x Full, {row_s['speedup_vs_prefix_d0']:.2f}x Prefix)",
                flush=True,
            )

    if run_sweep and run_stride512_sweep and is_hybrid:
        sweep_items = items[:sweep_n]
        base_full_sub = float(np.mean(arm_ttfts["Full-Prefill"][:sweep_n]))
        base_pref_sub = float(np.mean(arm_ttfts[p_arm_name][:sweep_n]))
        full_f1_sub = float(np.mean(arm_f1s["Full-Prefill"][:sweep_n]) * 100.0)
        print(
            f"\n  [Sweep] Running p=512 stride Pareto sweep on N={len(sweep_items)} items...",
            flush=True,
        )
        eng_sw = LmfKvHybridEngine(
            model,
            tok,
            acl,
            system_prefix=SYS_PREFIX,
            page_size=512,
            refresh_ratio=0.15,
            boundary_tokens=32,
            gdn_storage="lowrank_int8",
            lowrank_r=16,
            active_threshold=0.01,
            enable_tier2=False,
        )
        sw_f1: dict[float, list[float]] = {r: [] for r in ratios}
        sw_ttft: dict[float, list[float]] = {r: [] for r in ratios}
        sw_rec: dict[float, list[float]] = {r: [] for r in ratios}
        for q_idx, ex in enumerate(sweep_items):
            ps = ex["permuted_passages"]
            dids = [f"sw{q_idx}_p{i}" for i in range(len(ps))]
            q_suf = format_query_suffix(ex["question"])
            for did, txt in zip(dids, ps):
                acl.set_doc_acl(did, {"g0"})
                eng_sw.put_document(did, txt)
                eng_sw.prewarm_document("u0", did)
            for r in ratios:
                if r == 0.0:
                    eng_sw.refresh_ratio = None
                    out_s = eng_sw.query(
                        "u0", dids, q_suf, mode="zero", max_tokens=max_gen_tokens
                    )
                else:
                    eng_sw.refresh_ratio = r
                    out_s = eng_sw.query(
                        "u0", dids, q_suf, mode="full", max_tokens=max_gen_tokens
                    )
                sw_f1[r].append(qa_f1_max(out_s.answer_text, ex["answers"]))
                sw_ttft[r].append(out_s.ttft_ms)
                sw_rec[r].append(
                    out_s.doc_tokens_recomputed / max(out_s.doc_tokens_total, 1)
                )
            eng_sw._tier1.clear()
            eng_sw._docs.clear()
            mx.clear_cache()
        del eng_sw
        mx.clear_cache()
        for r in ratios:
            fm, flo, fhi = bootstrap_ci_95(sw_f1[r])
            tm = float(np.mean(sw_ttft[r]))
            row_s = {
                "page_size": 512,
                "target_refresh_ratio": r,
                "actual_recomp_frac": round(float(np.mean(sw_rec[r])), 3),
                "f1_mean": fm,
                "f1_ci95": [flo, fhi],
                "full_f1_matched_subset": round(full_f1_sub, 2),
                "recovery_pct_of_full": round(100.0 * fm / max(full_f1_sub, 1e-6), 1),
                "ttft_mean_ms": round(tm, 1),
                "speedup_vs_full": round(base_full_sub / max(tm, 1e-3), 2),
                "speedup_vs_prefix_d0": round(base_pref_sub / max(tm, 1e-3), 2),
            }
            sweep_results.append(row_s)
            print(
                f"    p=512 r={r:.2f} (act={row_s['actual_recomp_frac']:.2f}): "
                f"F1={fm:.2f}% ({row_s['recovery_pct_of_full']:.1f}% rec) [{flo:.1f}, {fhi:.1f}], TTFT={tm:.0f}ms "
                f"({row_s['speedup_vs_full']:.2f}x Full, {row_s['speedup_vs_prefix_d0']:.2f}x Prefix)",
                flush=True,
            )

    mean_doc_toks = round(arm_doc_toks["Full-Prefill"] / max(len(items), 1), 1)
    mean_passages = round(
        float(np.mean([len(ex["permuted_passages"]) for ex in items])), 1
    )
    return {
        "model": model_label,
        "dataset": dataset_name,
        "n_queries": len(items),
        "mean_passages_per_query": mean_passages,
        "mean_doc_tokens_per_query": mean_doc_toks,
        "full_prefill_entropy_nats_mean": round(float(np.mean(full_entropies)), 4),
        "arms": summary_arms,
        "paired_comparisons": paired_comparisons,
        "pareto_sweep": sweep_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-2wiki", type=int, default=200)
    parser.add_argument("--n-musique", type=int, default=200)
    parser.add_argument(
        "--output",
        type=str,
        default=str(RESULTS_DIR / "exp2_longbench_hybrid_pic.json"),
    )
    args = parser.parse_args()

    t0 = time.time()
    twowiki_items = load_longbench_subset(
        "2wikimqa", args.n_2wiki, max_chars=None, seed=2026
    )
    musique_items = load_longbench_subset(
        "musique", args.n_musique, max_chars=None, seed=2027
    )

    out_file = Path(args.output)
    all_runs: list[dict[str, Any]] = []

    def _save_checkpoint() -> None:
        payload = {
            "benchmark": "THUDM/LongBench (2wikimqa + musique, unfiltered)",
            "n_2wikimqa": len(twowiki_items),
            "n_musique": len(musique_items),
            "elapsed_sec": round(time.time() - t0, 1),
            "runs": all_runs,
        }
        out_file.write_text(json.dumps(payload, indent=2))

    # 1. Closest Available Same-Family Pure-Transformer: Qwen3-4B-4bit on 2WikiMultihopQA
    m_pure, t_pure = load("mlx-community/Qwen3-4B-4bit")
    all_runs.append(
        evaluate_model_on_dataset(
            m_pure,
            t_pure,
            "Qwen3-4B-4bit",
            is_hybrid=False,
            dataset_name="2wikimqa",
            items=twowiki_items,
            run_sweep=True,
            run_stride512_sweep=False,
        )
    )
    _save_checkpoint()
    del m_pure, t_pure
    mx.clear_cache()

    # 2. Hybrid Qwen3.5-4B-4bit on 2WikiMultihopQA + MuSiQue
    m_4b, t_4b = load("mlx-community/Qwen3.5-4B-4bit")
    all_runs.append(
        evaluate_model_on_dataset(
            m_4b,
            t_4b,
            "Qwen3.5-4B-4bit",
            is_hybrid=True,
            dataset_name="2wikimqa",
            items=twowiki_items,
            run_sweep=True,
            run_stride512_sweep=False,
        )
    )
    _save_checkpoint()
    all_runs.append(
        evaluate_model_on_dataset(
            m_4b,
            t_4b,
            "Qwen3.5-4B-4bit",
            is_hybrid=True,
            dataset_name="musique",
            items=musique_items,
            run_sweep=False,
            run_stride512_sweep=False,
        )
    )
    _save_checkpoint()
    del m_4b, t_4b
    mx.clear_cache()

    # 3. Hybrid Qwen3.5-9B-4bit on 2WikiMultihopQA (with refresh + p=512 sweep) + MuSiQue
    m_9b, t_9b = load("mlx-community/Qwen3.5-9B-4bit")
    all_runs.append(
        evaluate_model_on_dataset(
            m_9b,
            t_9b,
            "Qwen3.5-9B-4bit",
            is_hybrid=True,
            dataset_name="2wikimqa",
            items=twowiki_items,
            run_sweep=True,
            run_stride512_sweep=True,
        )
    )
    _save_checkpoint()
    all_runs.append(
        evaluate_model_on_dataset(
            m_9b,
            t_9b,
            "Qwen3.5-9B-4bit",
            is_hybrid=True,
            dataset_name="musique",
            items=musique_items,
            run_sweep=False,
            run_stride512_sweep=False,
        )
    )
    _save_checkpoint()
    del m_9b, t_9b
    mx.clear_cache()

    print(
        f"\nSaved {out_file} in {round(time.time() - t0, 1):.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
