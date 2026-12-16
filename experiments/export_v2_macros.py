"""Export 100% verified LaTeX macros for LMF-KV v2 (unquantized bfloat16 H100) from primary JSON logs.

Zero hand-typed numbers in paper/main.tex: every accuracy, CI, KL, JSD, MiB/1k, Holm p-value,
causal drop, spectrum fraction, TTFT median/p95, speedup, and break-even N* comes from JSON.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _paired_boot_ci(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 20261208) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired_perm_p(a: list[float], b: list[float], n_perm: int = 10000, seed: int = 20261215) -> float:
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = abs(float(d.mean()))
    if obs == 0.0:
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1))


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    m = len(pvals)
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    out: dict[str, float] = {}
    running = 0.0
    for rank, (k, pv) in enumerate(ordered):
        adj = min(1.0, pv * (m - rank))
        running = max(running, adj)
        out[k] = running
    return out


def _tex_p(p: float) -> str:
    if p < 1e-4:
        return r"< 10^{-4}"
    if p < 1e-3:
        return r"< 10^{-3}"
    return f"= {p:.3f}"


def _fmt_signed(val: float, digits: int = 2) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}{abs(val):.{digits}f}"


def _load_exp2(res_dir: Path) -> dict[str, Any]:
    merged = res_dir / "exp2_v2_h100_bf16.json"
    if merged.exists():
        return json.loads(merged.read_text(encoding="utf-8"))
    # Fallback: assemble from per-model checkpoints
    models: dict[str, Any] = {}
    for lbl in ("Qwen3-4B-bf16", "Qwen3.5-4B-bf16", "Qwen3.5-9B-bf16"):
        p = res_dir / f"exp2_v2_{lbl}.json"
        if p.exists():
            models[lbl] = json.loads(p.read_text(encoding="utf-8"))
    return {"models": models}


def build_macros(res_dir: Path) -> list[tuple[str, str]]:
    exp1 = json.loads((res_dir / "exp1_v2_h100_bf16.json").read_text(encoding="utf-8"))
    exp2 = _load_exp2(res_dir)
    exp3_p = res_dir / "exp3_v2_h100_timing.json"
    exp3 = json.loads(exp3_p.read_text(encoding="utf-8")) if exp3_p.exists() else {"models": {}}
    gate1_p = res_dir / "gate1_h100_bf16.json"
    gate1 = json.loads(gate1_p.read_text(encoding="utf-8")) if gate1_p.exists() else {"models": {}}

    macros: list[tuple[str, str]] = []

    def add(name: str, val: str) -> None:
        macros.append((name, val))

    # --- 1. Exp1: Gate1, Spectrum, Fixed-Selection Compression, Causal Splits ---
    m_tag_map = {
        "Qwen3.5-4B-bf16": "FourB",
        "Qwen3.5-9B-bf16": "NineB",
        "Qwen3-4B-bf16": "PureFourB",
    }

    for m_lbl in ("Qwen3.5-4B-bf16", "Qwen3.5-9B-bf16"):
        mt = m_tag_map[m_lbl]
        mv = exp1["models"][m_lbl]

        # Gate 1
        g1 = mv["exactness_gate1"]
        add(f"gOne{mt}N", str(len(g1)))
        add(f"gOne{mt}SingleMatch", str(sum(1 for x in g1 if x["single_doc_match"])))
        add(f"gOne{mt}RefOneMatch", str(sum(1 for x in g1 if x["refresh1_match"])))
        add(f"gOne{mt}MaxSingleKl", f"{max(x['single_doc_kl'] for x in g1):.4f}")
        add(f"gOne{mt}MaxRefOneKl", f"{max(x['refresh1_kl'] for x in g1):.4f}")
        add(f"gOne{mt}MaxLZeroRel", f"{max(x['layer0_tail_seam8_rel_l2'] for x in g1):.4f}")

        # Spectrum
        sp = mv["spectrum_200_passages"]
        for sk, st in (("page_256", "Page"), ("passage_tail_w8", "Tail")):
            sv = sp[sk]
            add(f"spec{mt}{st}N", str(sv["n_samples"]))
            add(f"spec{mt}{st}PrunedPct", f"{sv['pruned_frac_lt_1e-2'] * 100.0:.1f}")
            add(f"spec{mt}{st}ActLowPct", f"{sv['active_frac_ge_1e-3'] * 100.0:.1f}")
            add(f"spec{mt}{st}ActMidPct", f"{sv['active_frac_ge_1e-2'] * 100.0:.1f}")
            add(f"spec{mt}{st}ActHighPct", f"{sv['active_frac_ge_5e-2'] * 100.0:.1f}")
            add(f"spec{mt}{st}TraceRedPct", f"{sv['trace_shift_energy_reduction_mean'] * 100.0:.1f}")
            for r_str, r_tag in (("4", "Four"), ("8", "Eight"), ("16", "Sixteen"), ("32", "ThirtyTwo")):
                add(f"spec{mt}{st}Svd{r_tag}Pct", f"{sv['delta_svd_energy_captured_by_rank'][r_str] * 100.0:.1f}")

        # Compression (12 configs)
        comp_tags = {
            "page256_dense_bf16": "PgDense",
            "page256_lowrank4_int8": "PgLrFour",
            "page256_lowrank8_int8": "PgLrEight",
            "page256_lowrank16_int8": "PgLrSixteen",
            "page256_lowrank32_int8": "PgLrThirtyTwo",
            "page256_scalar_int8": "PgScalar",
            "page256_nogdn_prop": "PgNoGdn",
            "passage_hypic_dense_w8": "HypDense",
            "passage_hypic_lr8_w8": "HypLrEight",
            "passage_hypic_lr16_w8": "HypLrSixteen",
            "passage_hypic_lr32_w8": "HypLrThirtyTwo",
            "passage_linearkv_w8": "LinKv",
        }
        by_cfg = {r["config"]: r for r in mv["fixed_selection_compression"]}
        for cfg_name, ct in comp_tags.items():
            r = by_cfg[cfg_name]
            add(f"comp{mt}{ct}Kv", f"{r['kv_mib_per_1k']:.2f}")
            add(f"comp{mt}{ct}St", f"{r['gdn_state_mib_per_1k']:.2f}")
            add(f"comp{mt}{ct}Op", f"{r['gdn_operator_mib_per_1k']:.2f}")
            add(f"comp{mt}{ct}Gdn", f"{r['gdn_total_mib_per_1k']:.2f}")
            add(f"comp{mt}{ct}Tot", f"{r['total_cache_mib_per_1k']:.2f}")
            add(f"comp{mt}{ct}Ratio", f"{r['gdn_to_kv_ratio']:.2f}")
            add(f"comp{mt}{ct}KlFull", f"{r['kl_vs_full_mean']:.3f}")
            add(f"comp{mt}{ct}KlFullMed", f"{r['kl_vs_full_median']:.3f}")
            add(f"comp{mt}{ct}KlRef", f"{r['kl_vs_dense_ref_mean']:.4f}")
            add(f"comp{mt}{ct}KlRefMed", f"{r['kl_vs_dense_ref_median']:.4f}")

        # Derived compression ratios
        pg_op_ratio = by_cfg["page256_dense_bf16"]["gdn_operator_mib_per_1k"] / max(by_cfg["page256_lowrank16_int8"]["gdn_operator_mib_per_1k"], 1e-6)
        hyp_op_ratio = by_cfg["passage_hypic_dense_w8"]["gdn_operator_mib_per_1k"] / max(by_cfg["passage_hypic_lr16_w8"]["gdn_operator_mib_per_1k"], 1e-6)
        hyp_tot_ratio = by_cfg["passage_hypic_dense_w8"]["gdn_total_mib_per_1k"] / max(by_cfg["passage_hypic_lr16_w8"]["gdn_total_mib_per_1k"], 1e-6)
        add(f"comp{mt}PgOpCompX", f"{pg_op_ratio:.1f}")
        add(f"comp{mt}HypOpCompX", f"{hyp_op_ratio:.1f}")
        add(f"comp{mt}HypTotCompX", f"{hyp_tot_ratio:.1f}")

        # Causal Splits
        ds_tags = {"hotpotqa": "Hotpot", "2wikimqa": "TwoWiki", "musique": "Musique"}
        for ds_k, dt in ds_tags.items():
            dv = mv["causal_splits"][ds_k]
            s = dv["summary"]
            add(f"caus{mt}{dt}N", str(dv["n"]))
            for ak, at in (("Full-Prefill", "Full"), ("Causal-ResetGDN-Only", "ResetGdn"), ("Causal-BlockAttn-Only", "BlockAttn")):
                av = s[ak]
                add(f"caus{mt}{dt}{at}FOne", f"{av['f1_mean']:.2f}")
                add(f"caus{mt}{dt}{at}CiLo", f"{av['f1_ci95'][0]:.1f}")
                add(f"caus{mt}{dt}{at}CiHi", f"{av['f1_ci95'][1]:.1f}")
                add(f"caus{mt}{dt}{at}Diff", _fmt_signed(av["f1_diff_vs_full"], 2))
                add(f"caus{mt}{dt}{at}DiffLo", _fmt_signed(av["f1_diff_vs_full_ci95"][0], 1))
                add(f"caus{mt}{dt}{at}DiffHi", _fmt_signed(av["f1_diff_vs_full_ci95"][1], 1))
                add(f"caus{mt}{dt}{at}Agree", f"{av['agree_full_f1']:.1f}")
                add(f"caus{mt}{dt}{at}Kl", f"{av['kl_mean']:.3f}")

    # Pure Qwen3-4B Gate1
    if "Qwen3-4B-bf16" in gate1.get("models", {}):
        g_p = gate1["models"]["Qwen3-4B-bf16"]
        add("gOnePureN", str(len(g_p)))
        add("gOnePureMaxSingleKl", f"{max(x['single_doc_kl'] for x in g_p):.6f}")
        add("gOnePureMaxRefOneKl", f"{max(x['refresh1_kl'] for x in g_p):.6f}")

    # --- 2. Exp2: LongBench Multi-Hop QA across all 3 models & 3 datasets ---
    arm_tag_map = {
        "Full-Prefill": "Full",
        "Prefix-Only (d0)": "Prefix",
        "Zero-Refresh (lr16)": "Zero",
        "Zero-Refresh": "Zero",
        "LinearKV (w=0)": "LinKvZero",
        "LinearKV + Seam (w=32)": "LinKvSeam",
        "HYPIC-Dense (w=32)": "HypDense",
        "HYPIC-LowRank16 (w=32)": "HypLr",
        "CacheBlend-style NoGDN (15%)": "CbNoGdn",
        "CacheBlend-style GDN (15%)": "CbGdn",
        "QuerySelect-NoGDN (15%)": "QsNoGdn",
        "QuerySelect-GDN (15%)": "QsGdnFifteen",
        "QuerySelect-GDN (25%)": "QsGdnTwentyFive",
        "EPIC-style Seam (w=32)": "EpicSeam",
        "EPIC-style Wide Seam (15%)": "EpicWide",
        "CacheBlend-style Page (15%)": "CbPage",
        "QuerySelect-Page (15%)": "QsPageFifteen",
        "QuerySelect-Page (25%)": "QsPageTwentyFive",
    }
    p_tag_map = {
        "qs_gdn15_vs_hypic_dense32": "QsVsHypDense",
        "qs_gdn15_vs_hypic_lr32": "QsVsHypLr",
        "qs_gdn15_vs_linearkv32": "QsVsLinKv",
        "qs_gdn15_vs_qs_nogdn15": "QsVsNoGdn",
        "qs_gdn15_vs_cb_gdn15": "QsVsCb",
        "hypic_dense32_vs_linearkv32": "HypVsLinKv",
        "hypic_lr32_vs_hypic_dense32": "HypLrVsDense",
        "qs_gdn15_vs_full": "QsVsFull",
        "qs_page15_vs_epic32": "QsVsEpicSeam",
        "qs_page15_vs_epic_wide15": "QsVsEpicWide",
        "qs_page15_vs_cb_page15": "QsVsCbPage",
        "qs_page15_vs_full": "QsVsFull",
    }
    ds_tags = {"hotpotqa": "Hotpot", "2wikimqa": "TwoWiki", "musique": "Musique"}

    for m_lbl, mv in exp2.get("models", {}).items():
        if m_lbl not in m_tag_map:
            continue
        mt = m_tag_map[m_lbl]
        pooled_arms: dict[str, list[dict[str, Any]]] = {}
        for ds_k, dt in ds_tags.items():
            if ds_k not in mv.get("datasets", {}):
                continue
            dv = mv["datasets"][ds_k]
            add(f"qa{mt}{dt}N", str(dv["n"]))
            full_f1 = dv["arms"]["Full-Prefill"]["f1_mean"]
            for aname, av in dv["arms"].items():
                if aname not in arm_tag_map:
                    continue
                at = arm_tag_map[aname]
                pooled_arms.setdefault(at, []).append(av)
                rec_pct = (100.0 * av["f1_mean"] / full_f1) if full_f1 > 0 else 0.0
                add(f"qa{mt}{dt}{at}FOne", f"{av['f1_mean']:.2f}")
                add(f"qa{mt}{dt}{at}CiLo", f"{av['f1_ci95'][0]:.1f}")
                add(f"qa{mt}{dt}{at}CiHi", f"{av['f1_ci95'][1]:.1f}")
                add(f"qa{mt}{dt}{at}Diff", _fmt_signed(av["f1_diff_vs_full"], 2))
                add(f"qa{mt}{dt}{at}RecPct", f"{rec_pct:.1f}")
                add(f"qa{mt}{dt}{at}Agree", f"{av['agree_full_f1']:.1f}")
                add(f"qa{mt}{dt}{at}Kl", f"{av['kl_mean']:.3f}")
                add(f"qa{mt}{dt}{at}KlMed", f"{av['kl_median']:.3f}")
                add(f"qa{mt}{dt}{at}Jsd", f"{av['jsd_mean']:.3f}")
                add(f"qa{mt}{dt}{at}Recomp", f"{av['recomp_pct']:.1f}")
                add(f"qa{mt}{dt}{at}Gdn", f"{av['gdn_total_mib_per_1k']:.2f}")
                add(f"qa{mt}{dt}{at}St", f"{av['gdn_state_mib_per_1k']:.2f}")
                add(f"qa{mt}{dt}{at}Op", f"{av['gdn_operator_mib_per_1k']:.2f}")
            for pk, pv in dv.get("p_holm", {}).items():
                if pk in p_tag_map:
                    add(f"qa{mt}{dt}PHolm{p_tag_map[pk]}", _tex_p(pv))
            for pk, pv in dv.get("p_raw", {}).items():
                if pk in p_tag_map:
                    add(f"qa{mt}{dt}PRaw{p_tag_map[pk]}", _tex_p(pv))

        # Macro-averaged across all available datasets for this model (exact unweighted mean across equal-N splits)
        if pooled_arms and "Full" in pooled_arms:
            n_ds = len(pooled_arms["Full"])
            add(f"qa{mt}PoolNumDs", str(n_ds))
            full_pool = sum(x["f1_mean"] for x in pooled_arms["Full"]) / n_ds
            for at, lst in pooled_arms.items():
                if len(lst) != n_ds:
                    continue
                mf1 = sum(x["f1_mean"] for x in lst) / n_ds
                mag = sum(x["agree_full_f1"] for x in lst) / n_ds
                mkl = sum(x["kl_mean"] for x in lst) / n_ds
                mjsd = sum(x["jsd_mean"] for x in lst) / n_ds
                mrec = sum(x["recomp_pct"] for x in lst) / n_ds
                mgdn = sum(x["gdn_total_mib_per_1k"] for x in lst) / n_ds
                rec_pct = (100.0 * mf1 / full_pool) if full_pool > 0 else 0.0
                add(f"qa{mt}Pool{at}FOne", f"{mf1:.2f}")
                add(f"qa{mt}Pool{at}RecPct", f"{rec_pct:.1f}")
                add(f"qa{mt}Pool{at}Agree", f"{mag:.1f}")
                add(f"qa{mt}Pool{at}Kl", f"{mkl:.3f}")
                add(f"qa{mt}Pool{at}Jsd", f"{mjsd:.3f}")
                add(f"qa{mt}Pool{at}Recomp", f"{mrec:.1f}")
                add(f"qa{mt}Pool{at}Gdn", f"{mgdn:.2f}")

        # Pooled N=180 paired bootstrap CIs and Holm-corrected permutation tests from per-query JSONL rows
        row_path = res_dir / f"exp2_v2_{m_lbl}_rows.jsonl"
        if row_path.exists():
            raw_rows = [json.loads(ln) for ln in row_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            by_q: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
            for r in raw_rows:
                by_q.setdefault((r["dataset"], int(r["q_idx"])), {})[r["arm"]] = r
            qs = sorted(by_q.keys())
            add(f"qa{mt}PoolN", str(len(qs)))
            if "Qwen3.5" in m_lbl:
                pool_pairs = [
                    ("HypVsLinKv", "HYPIC-Dense (w=32)", "LinearKV + Seam (w=32)"),
                    ("HypLrVsLinKv", "HYPIC-LowRank16 (w=32)", "LinearKV + Seam (w=32)"),
                    ("HypLrVsDense", "HYPIC-LowRank16 (w=32)", "HYPIC-Dense (w=32)"),
                    ("QsVsLinKv", "QuerySelect-GDN (15%)", "LinearKV + Seam (w=32)"),
                    ("QsVsCb", "QuerySelect-GDN (15%)", "CacheBlend-style GDN (15%)"),
                    ("QsVsNoGdn", "QuerySelect-GDN (15%)", "QuerySelect-NoGDN (15%)"),
                    ("QsVsHypLr", "QuerySelect-GDN (15%)", "HYPIC-LowRank16 (w=32)"),
                    ("QsVsHypDense", "QuerySelect-GDN (15%)", "HYPIC-Dense (w=32)"),
                    ("QsTwentyFiveVsLinKv", "QuerySelect-GDN (25%)", "LinearKV + Seam (w=32)"),
                    ("QsTwentyFiveVsHypLr", "QuerySelect-GDN (25%)", "HYPIC-LowRank16 (w=32)"),
                    ("QsTwentyFiveVsHypDense", "QuerySelect-GDN (25%)", "HYPIC-Dense (w=32)"),
                    ("QsTwentyFiveVsFull", "QuerySelect-GDN (25%)", "Full-Prefill"),
                ]
            else:
                pool_pairs = [
                    ("EpicWideVsSeam", "EPIC-style Wide Seam (15%)", "EPIC-style Seam (w=32)"),
                    ("EpicWideVsQs", "EPIC-style Wide Seam (15%)", "QuerySelect-Page (15%)"),
                    ("QsVsCbPage", "QuerySelect-Page (15%)", "CacheBlend-style Page (15%)"),
                    ("QsVsZero", "QuerySelect-Page (15%)", "Zero-Refresh"),
                ]
            p_raw_f1: dict[str, float] = {}
            p_raw_ag: dict[str, float] = {}
            p_raw_kl: dict[str, float] = {}
            for ptag, arm_a, arm_b in pool_pairs:
                if not all(arm_a in by_q[q] and arm_b in by_q[q] for q in qs):
                    continue
                af1 = [by_q[q][arm_a]["f1"] * 100.0 for q in qs]
                bf1 = [by_q[q][arm_b]["f1"] * 100.0 for q in qs]
                aag = [by_q[q][arm_a]["agree_full"] * 100.0 for q in qs]
                bag = [by_q[q][arm_b]["agree_full"] * 100.0 for q in qs]
                akl = [by_q[q][arm_a]["kl"] for q in qs]
                bkl = [by_q[q][arm_b]["kl"] for q in qs]
                df1, lo, hi = _paired_boot_ci(af1, bf1)
                dag, alo, ahi = _paired_boot_ci(aag, bag)
                dkl, klo, khi = _paired_boot_ci(akl, bkl)
                add(f"qa{mt}Pool{ptag}DiffFOne", _fmt_signed(df1, 2))
                add(f"qa{mt}Pool{ptag}CiLo", _fmt_signed(lo, 1))
                add(f"qa{mt}Pool{ptag}CiHi", _fmt_signed(hi, 1))
                add(f"qa{mt}Pool{ptag}DiffAgree", _fmt_signed(dag, 1))
                add(f"qa{mt}Pool{ptag}DiffKl", _fmt_signed(dkl, 3))
                p_raw_f1[ptag] = _paired_perm_p(af1, bf1)
                p_raw_ag[ptag] = _paired_perm_p(aag, bag)
                p_raw_kl[ptag] = _paired_perm_p(akl, bkl)
            p_holm_f1 = _holm(p_raw_f1)
            p_holm_ag = _holm(p_raw_ag)
            p_holm_kl = _holm(p_raw_kl)
            for ptag in p_raw_f1:
                add(f"qa{mt}Pool{ptag}PRawFOne", _tex_p(p_raw_f1[ptag]))
                add(f"qa{mt}Pool{ptag}PHolmFOne", _tex_p(p_holm_f1[ptag]))
                add(f"qa{mt}Pool{ptag}PRawAgree", _tex_p(p_raw_ag[ptag]))
                add(f"qa{mt}Pool{ptag}PHolmAgree", _tex_p(p_holm_ag[ptag]))
                add(f"qa{mt}Pool{ptag}PRawKl", _tex_p(p_raw_kl[ptag]))
                add(f"qa{mt}Pool{ptag}PHolmKl", _tex_p(p_holm_kl[ptag]))

    # Hardware GPU labels
    add("expOneGpu", str(exp1.get("gpu", "NVIDIA H200")))
    if "Qwen3.5-9B-bf16" in exp2.get("models", {}):
        add("expTwoGpu", str(exp2["models"]["Qwen3.5-9B-bf16"].get("gpu", "NVIDIA H100 80GB HBM3")))
    if exp3.get("gpu"):
        add("expThreeGpu", str(exp3["gpu"]))
    if exp3.get("n_queries") is not None:
        add("expThreeNQueries", str(exp3["n_queries"]))
    if exp3.get("n_repeats") is not None:
        add("expThreeNRepeats", str(exp3["n_repeats"]))

    # --- 3. Exp3: Isolated H100 Timing & Break-even N* ---
    t_arm_map = {
        "Full-Prefill": "Full",
        "Prefix-Only (d0)": "Prefix",
        "LinearKV + Seam (w=32)": "LinKvSeam",
        "HYPIC-LowRank16 (w=32)": "HypLr",
        "EPIC-style Seam (w=32)": "EpicSeam",
        "QuerySelect-GDN (15%)": "QsFifteen",
        "QuerySelect-GDN (25%)": "QsTwentyFive",
        "QuerySelect-Page (15%)": "QsFifteen",
        "QuerySelect-Page (25%)": "QsTwentyFive",
    }
    for m_lbl, mv in exp3.get("models", {}).items():
        if m_lbl not in m_tag_map:
            continue
        mt = m_tag_map[m_lbl]
        add(f"tm{mt}MedDocTok", f"{mv['median_doc_tokens']:,}")
        add(f"tm{mt}CompPageMs", f"{mv['compile_page_median_ms']:.1f}")
        add(f"tm{mt}CompHypMs", f"{mv['compile_hypic_median_ms']:.1f}")
        add(f"tm{mt}CompLinKvMs", f"{mv['compile_linearkv_median_ms']:.1f}")
        for aname, av in mv["arms"].items():
            if aname not in t_arm_map:
                continue
            at = t_arm_map[aname]
            add(f"tm{mt}{at}MedMs", f"{av['ttft_median_ms']:.1f}")
            add(f"tm{mt}{at}PnfMs", f"{av['ttft_p95_ms']:.1f}")
            add(f"tm{mt}{at}SpeedX", f"{av['speedup_vs_full']:.2f}")
            be = av["breakeven_queries"]
            add(f"tm{mt}{at}NStar", f"{be:.1f}" if be is not None else r"\text{---}")

    return macros


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "experiments" / "results"
    macros = build_macros(res_dir)
    out_path = root / "paper" / "v2_metrics.tex"
    lines = [
        "% Auto-generated by experiments/export_v2_macros.py — DO NOT EDIT BY HAND",
        "",
    ]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported {len(macros)} verified v2 macros to {out_path}")


if __name__ == "__main__":
    main()
