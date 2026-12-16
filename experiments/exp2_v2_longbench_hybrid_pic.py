"""[ARCHIVAL — legacy 4-bit MLX path; superseded by modal_lmf_kv_v2.py for paper bfloat16 results.]

Experiment 2 v2 (PREREG_V2_HYBRID_PIC):
Public LongBench Multi-Hop QA (HotpotQA, 2WikiMultihopQA, MuSiQue) across:
  - Pure-Transformer control: Qwen3-4B-4bit (ALL 3 datasets, matched budgets)
  - 3:1 Hybrids: Qwen3.5-4B-4bit & Qwen3.5-9B-4bit
Comparing:
  - Full-Prefill, Prefix-Only (d0 hit), Zero-Refresh (lr16),
  - Faithful LinearKV (w=0, w=8, w=32),
  - Faithful HYPIC-Dense (w=8, w=32) & HYPIC-LowRank16 (w=32),
  - CacheBlend-style (15%), QuerySelect-NoGDN (15%), QuerySelect-GDN (15% & 25%),
with full per-query JSONL logs, 95% paired bootstrap CIs, and Holm-Bonferroni paired permutation tests.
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
from exp_longbench_hybrid_pic import (
    SYS_PREFIX,
    bootstrap_ci_95,
    format_query_suffix,
    kl_and_jsd_from_logits,
    load_longbench_subset,
    paired_bootstrap_diff_ci,
    qa_f1_max,
    qa_f1_single,
)

RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def paired_perm_p(scores_a: list[float], scores_b: list[float], n_perm: int = 10000, seed: int = 20261215) -> float:
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    obs = abs(float(diff.mean()))
    if obs <= 1e-12:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    null_means = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((np.sum(null_means >= obs) + 1) / (n_perm + 1))


def holm_correct(p_map: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, float] = {}
    run_max = 0.0
    for rank, (k, pv) in enumerate(ordered):
        adj = min(1.0, pv * (m - rank))
        run_max = max(run_max, adj)
        out[k] = round(run_max, 5)
    return out


def evaluate_model_dataset_v2(
    model: Any,
    tok: Any,
    model_label: str,
    is_hybrid: bool,
    dataset_name: str,
    items: list[dict[str, Any]],
    rows_fp: Any,
) -> dict[str, Any]:
    print(f"\n=== [{model_label}] Dataset={dataset_name} (N={len(items)}, hybrid={is_hybrid}) ===", flush=True)
    max_gen_tokens = 24

    if is_hybrid:
        # (arm_name, engine_group, link_mode, refresh_ratio, boundary_w)
        arm_specs: list[tuple[str, str, str, float, int]] = [
            ("Full-Prefill", "full", "full", 1.0, 0),
            ("Prefix-Only (d0)", "prefix", "prefix", 0.9, 0),
            ("Zero-Refresh (lr16)", "page_lr", "zero", 0.0, 0),
            ("LinearKV (w=0)", "tail_w8", "linearkv_zero", 0.0, 0),
            ("LinearKV + Seam (w=8)", "tail_w8", "linearkv_seam", 0.0, 8),
            ("LinearKV + Seam (w=32)", "tail_w32", "linearkv_seam", 0.0, 32),
            ("HYPIC-Dense (w=8)", "tail_w8", "hypic_dense", 0.0, 8),
            ("HYPIC-Dense (w=32)", "tail_w32", "hypic_dense", 0.0, 32),
            ("HYPIC-LowRank16 (w=32)", "tail_w32", "hypic_lowrank", 0.0, 32),
            ("CacheBlend-style NoGDN (15%)", "page_lr", "cacheblend_no_gdn", 0.15, 0),
            ("CacheBlend-style GDN (15%)", "page_lr", "cacheblend", 0.15, 0),
            ("QuerySelect-NoGDN (15%)", "page_lr", "no_gdn_prop", 0.15, 0),
            ("QuerySelect-GDN (15%)", "page_lr", "full", 0.15, 0),
            ("QuerySelect-GDN (25%)", "page_lr", "full", 0.25, 0),
        ]
    else:
        arm_specs = [
            ("Full-Prefill", "full", "full", 1.0, 0),
            ("Prefix-Only (d0)", "prefix", "prefix", 0.9, 0),
            ("Zero-Refresh", "pure", "zero", 0.0, 0),
            ("EPIC-style Seam (w=8)", "pure", "boundary", 0.0, 8),
            ("EPIC-style Seam (w=32)", "pure", "boundary", 0.0, 32),
            # Match token-level budget (0.165 of relocated -> ~15.0% of total doc tokens, matching page arms!)
            ("CacheBlend-style Token (15%)", "pure", "cacheblend_token", 0.165, 0),
            ("CacheBlend-style Page (15%)", "pure", "cacheblend", 0.15, 0),
            ("QuerySelect-Page (15%)", "pure", "full", 0.15, 0),
            ("QuerySelect-Page (25%)", "pure", "full", 0.25, 0),
        ]

    arm_names = [a[0] for a in arm_specs]
    arm_f1s = {a: [] for a in arm_names}
    arm_agree = {a: [] for a in arm_names}
    arm_kls = {a: [] for a in arm_names}
    arm_jsds = {a: [] for a in arm_names}
    arm_recs = {a: [] for a in arm_names}
    arm_kv_b = {a: 0 for a in arm_names}
    arm_gdn_st_b = {a: 0 for a in arm_names}
    arm_gdn_op_b = {a: 0 for a in arm_names}
    arm_doc_toks = {a: 0 for a in arm_names}

    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})

    eng_full = PrefixBaselineEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, per_principal_salt=True, max_entries=0, store_new_prefixes=False
    )
    eng_pref = PrefixBaselineEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, per_principal_salt=False, max_entries=4, store_new_prefixes=False
    )

    mod_engines: dict[str, LmfKvHybridEngine] = {}
    if is_hybrid:
        mod_engines["page_lr"] = LmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
            boundary_tokens=32, gdn_storage="lowrank_int8", lowrank_r=16, active_threshold=0.01, enable_tier2=False
        )
        mod_engines["tail_w8"] = LmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=None,
            boundary_tokens=8, passage_tail_seam=8, gdn_storage="lowrank_int8", lowrank_r=16, active_threshold=0.01, enable_tier2=False
        )
        mod_engines["tail_w32"] = LmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=None,
            boundary_tokens=32, passage_tail_seam=32, gdn_storage="lowrank_int8", lowrank_r=16, active_threshold=0.01, enable_tier2=False
        )
    else:
        mod_engines["pure"] = LmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
            boundary_tokens=32, gdn_storage="dense", enable_tier2=False
        )

    t_ds = time.time()
    for q_idx, ex in enumerate(items):
        ps = ex["permuted_passages"]
        dids = [f"v2_{dataset_name}_q{q_idx}_p{i}" for i in range(len(ps))]
        q_suf = format_query_suffix(ex["question"])
        for did, txt in zip(dids, ps):
            acl.set_doc_acl(did, {"g0"})
            eng_full.put_document(did, txt)
            eng_pref.put_document(did, txt)

        # 1. Full-Prefill oracle
        o_full = eng_full.query("u0", dids, q_suf, max_tokens=max_gen_tokens, return_logits=True)
        ref_logits = o_full.final_logits
        full_pred = o_full.answer_text

        q_record: dict[str, Any] = {
            "model": model_label,
            "dataset": dataset_name,
            "q_idx": q_idx,
            "id": ex["id"],
            "n_passages": len(ps),
            "doc_tokens": o_full.doc_tokens_total,
            "answers": ex["answers"],
            "arms": {},
        }

        def _log(arm_name: str, ans: str, logits: mx.array, rec: int, dtot: int, kv_b: int, st_b: int, op_b: int) -> None:
            f1 = qa_f1_max(ans, ex["answers"])
            ag = qa_f1_single(ans, full_pred)
            kl, jsd, _ = kl_and_jsd_from_logits(ref_logits, logits)
            rf = rec / max(dtot, 1)
            arm_f1s[arm_name].append(f1)
            arm_agree[arm_name].append(ag)
            arm_kls[arm_name].append(kl)
            arm_jsds[arm_name].append(jsd)
            arm_recs[arm_name].append(rf)
            arm_kv_b[arm_name] += kv_b
            arm_gdn_st_b[arm_name] += st_b
            arm_gdn_op_b[arm_name] += op_b
            arm_doc_toks[arm_name] += dtot
            q_record["arms"][arm_name] = {
                "pred": ans,
                "f1": round(f1, 4),
                "agree_full": round(ag, 4),
                "kl": round(kl, 4),
                "jsd": round(jsd, 4),
                "recomp_frac": round(rf, 4),
            }

        _log("Full-Prefill", full_pred, ref_logits, o_full.doc_tokens_total, o_full.doc_tokens_total, 0, 0, 0)

        # 2. Prefix-Only (d0 hit)
        eng_pref._prefix_store.clear()
        eng_pref.prewarm_document("u0", dids[0])
        o_pref = eng_pref.query("u0", dids, q_suf, max_tokens=max_gen_tokens, return_logits=True)
        _log("Prefix-Only (d0)", o_pref.answer_text, o_pref.final_logits, o_pref.doc_tokens_recomputed, o_pref.doc_tokens_total, 0, 0, 0)
        eng_pref._prefix_store.clear()
        eng_full._docs.clear()
        eng_pref._docs.clear()

        # 3. Modular groups (compile once per engine group!)
        by_group: dict[str, list[tuple[str, str, float, int]]] = {}
        for aname, grp, lmode, rrat, bw in arm_specs:
            if grp not in ("full", "prefix"):
                by_group.setdefault(grp, []).append((aname, lmode, rrat, bw))

        for grp, sub_arms in by_group.items():
            eng_m = mod_engines[grp]
            for did, txt in zip(dids, ps):
                eng_m.put_document(did, txt)
                eng_m.prewarm_document("u0", did)
            kv_b = eng_m.tier1_kv_nbytes
            for aname, lmode, rrat, bw in sub_arms:
                eng_m.refresh_ratio = rrat if rrat > 0.0 else None
                if bw > 0:
                    eng_m.boundary_tokens = bw
                out_m = eng_m.query("u0", dids, q_suf, mode=lmode, max_tokens=max_gen_tokens, return_logits=True)
                if not is_hybrid:
                    st_b, op_b = 0, 0
                elif lmode in ("linearkv_zero", "linearkv_seam"):
                    st_b, op_b = eng_m.tier1_linearkv_nbytes, 0
                elif lmode == "hypic_dense":
                    st_b, op_b = eng_m.tier1_hypic_dense_state_nbytes, eng_m.tier1_hypic_dense_operator_nbytes
                elif lmode == "hypic_lowrank":
                    st_b, op_b = eng_m.tier1_hypic_compressed_state_nbytes, eng_m.tier1_hypic_compressed_operator_nbytes
                elif lmode in ("no_gdn_prop", "cacheblend_no_gdn"):
                    st_b, op_b = eng_m.tier1_gdn_state_nbytes, 0
                else:
                    st_b, op_b = eng_m.tier1_gdn_state_nbytes, eng_m.tier1_gdn_operator_nbytes
                _log(aname, out_m.answer_text, out_m.final_logits, out_m.doc_tokens_recomputed, out_m.doc_tokens_total, kv_b, st_b, op_b)
            eng_m._tier1.clear()
            eng_m._docs.clear()
            mx.clear_cache()

        rows_fp.write(json.dumps(q_record) + "\n")
        rows_fp.flush()

        if (q_idx + 1) % 10 == 0 or (q_idx + 1) == len(items):
            if is_hybrid:
                print(
                    f"  [{q_idx+1:3d}/{len(items)}] Full={100*np.mean(arm_f1s['Full-Prefill']):.1f} | "
                    f"LKV32={100*np.mean(arm_f1s['LinearKV + Seam (w=32)']):.1f} | "
                    f"HYPIC8={100*np.mean(arm_f1s['HYPIC-Dense (w=8)']):.1f} | "
                    f"HYPIC32={100*np.mean(arm_f1s['HYPIC-Dense (w=32)']):.1f} | "
                    f"HYPIC-LR={100*np.mean(arm_f1s['HYPIC-LowRank16 (w=32)']):.1f} | "
                    f"QS15={100*np.mean(arm_f1s['QuerySelect-GDN (15%)']):.1f} | "
                    f"QS25={100*np.mean(arm_f1s['QuerySelect-GDN (25%)']):.1f} [{time.time()-t_ds:.0f}s]",
                    flush=True,
                )
            else:
                print(
                    f"  [{q_idx+1:3d}/{len(items)}] Full={100*np.mean(arm_f1s['Full-Prefill']):.1f} | "
                    f"EPIC32={100*np.mean(arm_f1s['EPIC-style Seam (w=32)']):.1f} | "
                    f"CB-Tok={100*np.mean(arm_f1s['CacheBlend-style Token (15%)']):.1f} | "
                    f"QS15={100*np.mean(arm_f1s['QuerySelect-Page (15%)']):.1f} [{time.time()-t_ds:.0f}s]",
                    flush=True,
                )

    summary_arms = {}
    for a in arm_names:
        fm, flo, fhi = bootstrap_ci_95(arm_f1s[a])
        am, alo, ahi = bootstrap_ci_95(arm_agree[a])
        dm, dlo, dhi = paired_bootstrap_diff_ci(arm_f1s[a], arm_f1s["Full-Prefill"])
        toks_k = max(arm_doc_toks[a] / 1000.0, 1e-6)
        kv_m = (arm_kv_b[a] / (1024.0**2)) / toks_k
        st_m = (arm_gdn_st_b[a] / (1024.0**2)) / toks_k
        op_m = (arm_gdn_op_b[a] / (1024.0**2)) / toks_k
        summary_arms[a] = {
            "f1_mean": fm,
            "f1_ci95": [flo, fhi],
            "f1_diff_vs_full": dm,
            "f1_diff_vs_full_ci95": [dlo, dhi],
            "agree_full_f1_mean": am,
            "agree_full_f1_ci95": [alo, ahi],
            "kl_mean": round(float(np.mean(arm_kls[a])), 4),
            "kl_median": round(float(np.median(arm_kls[a])), 4),
            "jsd_mean": round(float(np.mean(arm_jsds[a])), 4),
            "recomp_frac": round(float(np.mean(arm_recs[a])), 4),
            "kv_mib_per_1k": round(kv_m, 2),
            "gdn_state_mib_per_1k": round(st_m, 2),
            "gdn_operator_mib_per_1k": round(op_m, 2),
            "gdn_total_mib_per_1k": round(st_m + op_m, 2),
            "total_cache_mib_per_1k": round(kv_m + st_m + op_m, 2),
        }

    # Holm-Bonferroni corrected paired permutation tests on focal contrasts
    if is_hybrid:
        pair_specs = [
            ("hypic32_vs_lkv32", "HYPIC-Dense (w=32)", "LinearKV + Seam (w=32)"),
            ("hypic8_vs_lkv8", "HYPIC-Dense (w=8)", "LinearKV + Seam (w=8)"),
            ("hypic32_vs_hypiclr32", "HYPIC-Dense (w=32)", "HYPIC-LowRank16 (w=32)"),
            ("qs15_vs_hypic32", "QuerySelect-GDN (15%)", "HYPIC-Dense (w=32)"),
            ("qs15_vs_lkv32", "QuerySelect-GDN (15%)", "LinearKV + Seam (w=32)"),
            ("qs15_vs_qsnogdn15", "QuerySelect-GDN (15%)", "QuerySelect-NoGDN (15%)"),
            ("qs15_vs_cb15", "QuerySelect-GDN (15%)", "CacheBlend-style GDN (15%)"),
            ("qs25_vs_full", "QuerySelect-GDN (25%)", "Full-Prefill"),
        ]
    else:
        pair_specs = [
            ("qs15_vs_epic32", "QuerySelect-Page (15%)", "EPIC-style Seam (w=32)"),
            ("qs15_vs_cbtok15", "QuerySelect-Page (15%)", "CacheBlend-style Token (15%)"),
            ("qs15_vs_cbpage15", "QuerySelect-Page (15%)", "CacheBlend-style Page (15%)"),
        ]

    raw_ps = {k: paired_perm_p(arm_f1s[a], arm_f1s[b]) for k, a, b in pair_specs}
    holm_ps = holm_correct(raw_ps)
    paired_contrasts = {}
    for k, a, b in pair_specs:
        dm, dlo, dhi = paired_bootstrap_diff_ci(arm_f1s[a], arm_f1s[b])
        paired_contrasts[k] = {
            "arm_a": a,
            "arm_b": b,
            "f1_diff_mean": dm,
            "f1_diff_ci95": [dlo, dhi],
            "p_perm_raw": round(raw_ps[k], 5),
            "p_perm_holm": holm_ps[k],
        }

    return {
        "model": model_label,
        "dataset": dataset_name,
        "n_queries": len(items),
        "mean_doc_tokens": round(arm_doc_toks["Full-Prefill"] / max(len(items), 1), 1),
        "arms": summary_arms,
        "paired_contrasts": paired_contrasts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-hotpot", type=int, default=100)
    ap.add_argument("--n-2wiki", type=int, default=100)
    ap.add_argument("--n-musique", type=int, default=100)
    ap.add_argument("--out", default=str(RESULTS_DIR / "exp2_v2_longbench_hybrid_pic.json"))
    args = ap.parse_args()

    t0 = time.time()
    out_path = Path(args.out)
    rows_path = out_path.with_name(out_path.stem + "_rows.jsonl")

    hotpot_items = load_longbench_subset("hotpotqa", args.n_hotpot, max_chars=None, seed=2028)
    twowiki_items = load_longbench_subset("2wikimqa", args.n_2wiki, max_chars=None, seed=2026)
    musique_items = load_longbench_subset("musique", args.n_musique, max_chars=None, seed=2027)

    runs = []
    with rows_path.open("w", encoding="utf-8") as rows_fp:
        for label, repo_id, is_hyb in (
            ("Qwen3-4B-4bit", "mlx-community/Qwen3-4B-4bit", False),
            ("Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-4B-4bit", True),
            ("Qwen3.5-9B-4bit", "mlx-community/Qwen3.5-9B-4bit", True),
        ):
            model, tok = load(repo_id)
            for ds_name, ds_items in (
                ("hotpotqa", hotpot_items),
                ("2wikimqa", twowiki_items),
                ("musique", musique_items),
            ):
                runs.append(evaluate_model_dataset_v2(model, tok, label, is_hyb, ds_name, ds_items, rows_fp))
                out_path.write_text(
                    json.dumps(
                        {"protocol": "PREREG_V2_HYBRID_PIC", "elapsed_sec": round(time.time() - t0, 1), "runs": runs},
                        indent=2,
                    )
                )
            del model, tok
            mx.clear_cache()

    print(f"\nSaved {out_path} and {rows_path} in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
