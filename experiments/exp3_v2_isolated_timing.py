"""[ARCHIVAL — legacy 4-bit MLX path; superseded by modal_lmf_kv_v2.py for paper bfloat16 results.]

Experiment 3 v2 (PREREG_V2_HYBRID_PIC):
Isolated TTFT Latency, Offline Compile Cost, and Break-Even Reuse Benchmark.
Run ONLY when no competing MLX/GPU workloads are active on the host.
Uses randomized arm order, 3 repeats per query, symmetric pre-tokenized inputs, and reports median + p95 TTFT.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm import load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from lmf_kv import InMemoryAcl, LmfKvHybridEngine, PrefixBaselineEngine
from exp_longbench_hybrid_pic import SYS_PREFIX, format_query_suffix, load_longbench_subset

RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def benchmark_model_timing(
    model: Any, tok: Any, model_label: str, items: list[dict[str, Any]], repeats: int = 3
) -> dict[str, Any]:
    print(f"\n=== [{model_label}] Isolated Timing & Compile Break-Even (N={len(items)} x {repeats} repeats) ===", flush=True)
    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})

    eng_full = PrefixBaselineEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, per_principal_salt=True, max_entries=0, store_new_prefixes=False
    )
    eng_pref = PrefixBaselineEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, per_principal_salt=False, max_entries=4, store_new_prefixes=False
    )
    eng_page = LmfKvHybridEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
        boundary_tokens=32, gdn_storage="lowrank_int8", lowrank_r=16, active_threshold=0.01, enable_tier2=False
    )
    eng_hyp = LmfKvHybridEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=None,
        boundary_tokens=32, passage_tail_seam=32, gdn_storage="lowrank_int8", lowrank_r=16, active_threshold=0.01, enable_tier2=False
    )

    # Warmup kernels once
    acl.set_doc_acl("w0", {"g0"})
    acl.set_doc_acl("w1", {"g0"})
    for e in (eng_full, eng_pref, eng_page, eng_hyp):
        e.put_document("w0", "[Passage]\nWarmup passage one.\n\n")
        e.put_document("w1", "[Passage]\nWarmup passage two.\n\n")
    _ = eng_full.query("u0", ["w0", "w1"], format_query_suffix("Warmup?"), max_tokens=1)
    _ = eng_page.query("u0", ["w0", "w1"], format_query_suffix("Warmup?"), mode="full", max_tokens=1)
    _ = eng_hyp.query("u0", ["w0", "w1"], format_query_suffix("Warmup?"), mode="hypic_lowrank", max_tokens=1)
    for e in (eng_full, eng_pref, eng_page, eng_hyp):
        e._docs.clear()
        if hasattr(e, "_tier1"):
            e._tier1.clear()
    mx.clear_cache()

    arms = [
        "Full-Prefill",
        "Prefix-Only (d0)",
        "Zero-Refresh (lr16)",
        "LinearKV + Seam (w=32)",
        "HYPIC-Dense (w=32)",
        "HYPIC-LowRank16 (w=32)",
        "QuerySelect-GDN (15%)",
        "QuerySelect-GDN (25%)",
    ]
    ttfts: dict[str, list[float]] = {a: [] for a in arms}
    compile_page_ms_list: list[float] = []
    compile_hyp_ms_list: list[float] = []
    doc_tok_counts: list[int] = []
    rng = np.random.default_rng(20261215)

    for q_i, ex in enumerate(items):
        ps = ex["permuted_passages"]
        dids = [f"tm_q{q_i}_p{i}" for i in range(len(ps))]
        q_suf = format_query_suffix(ex["question"])
        for did, txt in zip(dids, ps):
            acl.set_doc_acl(did, {"g0"})
            eng_full.put_document(did, txt)
            eng_pref.put_document(did, txt)
            eng_page.put_document(did, txt)
            eng_hyp.put_document(did, txt)

        # Measure offline per-document compilation latency (all passages in context)
        t_c0 = time.perf_counter()
        for did in dids:
            eng_page.prewarm_document("u0", did)
        compile_page_ms_list.append((time.perf_counter() - t_c0) * 1000.0)

        t_h0 = time.perf_counter()
        for did in dids:
            eng_hyp.prewarm_document("u0", did)
        compile_hyp_ms_list.append((time.perf_counter() - t_h0) * 1000.0)

        eng_pref._prefix_store.clear()
        eng_pref.prewarm_document("u0", dids[0])

        # Randomized arm order across repeats
        for rep in range(repeats):
            order = list(arms)
            rng.shuffle(order)
            for arm in order:
                if arm == "Full-Prefill":
                    o = eng_full.query("u0", dids, q_suf, max_tokens=1)
                    if rep == 0:
                        doc_tok_counts.append(o.doc_tokens_total)
                elif arm == "Prefix-Only (d0)":
                    o = eng_pref.query("u0", dids, q_suf, max_tokens=1)
                elif arm == "Zero-Refresh (lr16)":
                    eng_page.refresh_ratio = None
                    o = eng_page.query("u0", dids, q_suf, mode="zero", max_tokens=1)
                elif arm == "LinearKV + Seam (w=32)":
                    o = eng_hyp.query("u0", dids, q_suf, mode="linearkv_seam", max_tokens=1)
                elif arm == "HYPIC-Dense (w=32)":
                    o = eng_hyp.query("u0", dids, q_suf, mode="hypic_dense", max_tokens=1)
                elif arm == "HYPIC-LowRank16 (w=32)":
                    o = eng_hyp.query("u0", dids, q_suf, mode="hypic_lowrank", max_tokens=1)
                elif arm == "QuerySelect-GDN (15%)":
                    eng_page.refresh_ratio = 0.15
                    o = eng_page.query("u0", dids, q_suf, mode="full", max_tokens=1)
                else:
                    eng_page.refresh_ratio = 0.25
                    o = eng_page.query("u0", dids, q_suf, mode="full", max_tokens=1)
                ttfts[arm].append(o.ttft_ms)

        for e in (eng_full, eng_pref, eng_page, eng_hyp):
            e._docs.clear()
            if hasattr(e, "_tier1"):
                e._tier1.clear()
        eng_pref._prefix_store.clear()
        mx.clear_cache()

    full_med = float(np.median(ttfts["Full-Prefill"]))
    comp_page_med = float(np.median(compile_page_ms_list))
    comp_hyp_med = float(np.median(compile_hyp_ms_list))
    summary = {}
    for a in arms:
        arr = np.asarray(ttfts[a], dtype=np.float64)
        med = float(np.median(arr))
        p95 = float(np.percentile(arr, 95))
        mean = float(np.mean(arr))
        comp_cost = comp_hyp_med if ("HYPIC" in a or "LinearKV" in a) else (comp_page_med if a not in ("Full-Prefill", "Prefix-Only (d0)") else 0.0)
        saving_per_q = max(full_med - med, 0.0)
        breakeven_n = round(comp_cost / saving_per_q, 2) if (comp_cost > 0 and saving_per_q > 1e-3) else None
        summary[a] = {
            "ttft_median_ms": round(med, 1),
            "ttft_p95_ms": round(p95, 1),
            "ttft_mean_ms": round(mean, 1),
            "speedup_vs_full_median": round(full_med / max(med, 1e-3), 2),
            "compile_context_median_ms": round(comp_cost, 1),
            "breakeven_reuse_queries": breakeven_n,
        }
        print(
            f"  {a:24s}: med={med:6.1f}ms p95={p95:6.1f}ms ({summary[a]['speedup_vs_full_median']:4.2f}x Full) "
            f"compile={comp_cost:6.1f}ms N*={breakeven_n}",
            flush=True,
        )
    return {
        "model": model_label,
        "n_contexts": len(items),
        "repeats": repeats,
        "mean_doc_tokens": round(float(np.mean(doc_tok_counts)), 1),
        "compile_page_median_ms": round(comp_page_med, 1),
        "compile_hypic_median_ms": round(comp_hyp_med, 1),
        "arms": summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ctx", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(RESULTS_DIR / "exp3_v2_isolated_timing.json"))
    args = ap.parse_args()

    t0 = time.time()
    items = load_longbench_subset("2wikimqa", args.n_ctx, max_chars=None, seed=2026)
    runs = []
    for label, repo_id in (
        ("Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-4B-4bit"),
        ("Qwen3.5-9B-4bit", "mlx-community/Qwen3.5-9B-4bit"),
    ):
        model, tok = load(repo_id)
        runs.append(benchmark_model_timing(model, tok, label, items, repeats=args.repeats))
        del model, tok
        mx.clear_cache()

    out_path = Path(args.out)
    out_path.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "runs": runs}, indent=2))
    print(f"\nSaved {out_path} in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
