"""Generate publication-grade vector figures for LMF-KV v2 (unquantized bfloat16 H100).

Uses TrueType fonts exclusively (pdf.fonttype = 42, zero Type-3 fonts) and readable >= 8.5pt labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_fig1(exp1: dict[str, Any], out_pdf: Path) -> None:
    """Fig 1: (a) Within-model causal attribution splits across 3 datasets x 2 models; (b) 768-head layer decay spectrum."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Within-model causal attribution F1 (N=50 x 3 datasets x 2 models)
    groups = [
        ("4B\nHotpot", "Qwen3.5-4B-bf16", "hotpotqa"),
        ("4B\n2Wiki", "Qwen3.5-4B-bf16", "2wikimqa"),
        ("4B\nMuSiQue", "Qwen3.5-4B-bf16", "musique"),
        ("9B\nHotpot", "Qwen3.5-9B-bf16", "hotpotqa"),
        ("9B\n2Wiki", "Qwen3.5-9B-bf16", "2wikimqa"),
        ("9B\nMuSiQue", "Qwen3.5-9B-bf16", "musique"),
    ]
    x = np.arange(len(groups))
    w = 0.25

    arms = [
        ("Full-Prefill", "Full-Prefill (exact)", "#2c3e50"),
        ("Causal-ResetGDN-Only", "ResetGDN-Only (exact attn)", "#d35400"),
        ("Causal-BlockAttn-Only", "BlockAttn-Only (exact GDN)", "#2471a3"),
    ]
    for idx, (ak, lbl, col) in enumerate(arms):
        vals, lo_e, hi_e = [], [], []
        for _, m_k, ds_k in groups:
            s = exp1["models"][m_k]["causal_splits"][ds_k]["summary"][ak]
            v = s["f1_mean"]
            lo, hi = s["f1_ci95"]
            vals.append(v)
            lo_e.append(max(0.0, v - lo))
            hi_e.append(max(0.0, hi - v))
        ax1.bar(
            x + (idx - 1) * w,
            vals,
            width=w,
            color=col,
            label=lbl,
            yerr=[lo_e, hi_e],
            capsize=2.0,
            error_kw={"elinewidth": 0.85, "ecolor": "#333333"},
        )
    ax1.axvline(2.5, color="#888888", linestyle=":", linewidth=0.9, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax1.set_ylabel("QA F1 (%) with 95% bootstrap CI")
    ax1.set_title("(a) Within-Model Causal Attribution (N=50/split)")
    ax1.set_ylim(0, 106)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax1.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.95, fontsize=6.7, borderpad=0.25, labelspacing=0.2, bbox_to_anchor=(0.56, 0.99))

    # Panel (b): Per-layer active-head fraction across 24 GDN layers (200 passages)
    lin_layers = np.arange(1, 25)
    sp4 = exp1["models"]["Qwen3.5-4B-bf16"]["spectrum_200_passages"]
    sp9 = exp1["models"]["Qwen3.5-9B-bf16"]["spectrum_200_passages"]
    ax2.plot(
        lin_layers,
        [100.0 * v for v in sp4["page_256"]["per_layer_active_frac_ge_1e-2"]],
        color="#2471a3", linestyle="-", marker="o", markersize=3.0, linewidth=1.4, label="4B Page-256",
    )
    ax2.plot(
        lin_layers,
        [100.0 * v for v in sp9["page_256"]["per_layer_active_frac_ge_1e-2"]],
        color="#1b4f72", linestyle="--", marker="s", markersize=2.8, linewidth=1.4, label="9B Page-256",
    )
    ax2.plot(
        lin_layers,
        [100.0 * v for v in sp4["passage_tail_w8"]["per_layer_active_frac_ge_1e-2"]],
        color="#d35400", linestyle="-", marker="^", markersize=3.0, linewidth=1.4, label="4B Passage Tail",
    )
    ax2.plot(
        lin_layers,
        [100.0 * v for v in sp9["passage_tail_w8"]["per_layer_active_frac_ge_1e-2"]],
        color="#a04000", linestyle="--", marker="v", markersize=2.8, linewidth=1.4, label="9B Passage Tail",
    )
    ax2.axhline(50.0, color="#666666", linestyle=":", linewidth=0.9, alpha=0.8)
    ax2.text(6.8, 5.5, "50.1%–56.4% heads pruned (<0.01)\nTrace shift: 91.7%–95.1% energy", fontsize=6.9,
             bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8f9f9", "edgecolor": "#cccccc", "alpha": 0.95})
    ax2.set_xlabel("GatedDeltaNet layer index (1..24)")
    ax2.set_ylabel("Active heads $\\geq 0.01$ RMS (%)")
    ax2.set_title("(b) 768-Head Operator Decay Spectrum")
    ax2.set_xlim(0.5, 24.5)
    ax2.set_ylim(0, 102)
    ax2.grid(True, linestyle="--", alpha=0.25)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.7, columnspacing=0.6, handlelength=1.6)

    fig.tight_layout(w_pad=1.3)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def make_fig2(exp1: dict[str, Any], out_pdf: Path) -> None:
    """Fig 2: (a) Fixed-selection GDN storage vs KL_ref (4B & 9B); (b) Separated State vs Operator storage breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Total GDN memory (MiB/1k) vs mean KL from dense reference (fixed selection, N=40)
    for m_lbl, col_pg, col_hyp, mk in (
        ("Qwen3.5-4B-bf16", "#2980b9", "#1e8449", "o"),
        ("Qwen3.5-9B-bf16", "#1b4f72", "#145a32", "s"),
    ):
        by_c = {r["config"]: r for r in exp1["models"][m_lbl]["fixed_selection_compression"]}
        # Page curve: Dense -> LR32 -> LR16 -> LR8 -> LR4 -> Scalar -> NoGDN
        pg_order = ["page256_dense_bf16", "page256_lowrank32_int8", "page256_lowrank16_int8", "page256_lowrank8_int8", "page256_lowrank4_int8", "page256_scalar_int8"]
        px = [by_c[c]["gdn_total_mib_per_1k"] for c in pg_order]
        py = [by_c[c]["kl_vs_dense_ref_mean"] for c in pg_order]
        tag = "4B" if "4B" in m_lbl else "9B"
        ax1.plot(px, py, color=col_pg, marker=mk, markersize=4.2, linewidth=1.4, linestyle="-" if tag == "4B" else "--", label=f"{tag} Page-256")

        # Passage HYPIC curve: Dense -> LR32 -> LR16 -> LR8 -> LinearKV
        hy_order = ["passage_hypic_dense_w8", "passage_hypic_lr32_w8", "passage_hypic_lr16_w8", "passage_hypic_lr8_w8", "passage_linearkv_w8"]
        hx = [by_c[c]["gdn_total_mib_per_1k"] for c in hy_order]
        hy = [by_c[c]["kl_vs_dense_ref_mean"] for c in hy_order]
        ax1.plot(hx, hy, color=col_hyp, marker=mk, markersize=4.5, linewidth=1.5, linestyle="-" if tag == "4B" else "--", label=f"{tag} Passage (HYPIC)")

    ax1.axvline(31.25, color="#c0392b", linestyle=":", linewidth=1.2)
    ax1.text(29.2, 0.295, "KV cache\n(31.25 MiB)", ha="right", fontsize=6.6, color="#c0392b", fontweight="bold")

    # Key point annotations (on 9B)
    by9 = {r["config"]: r for r in exp1["models"]["Qwen3.5-9B-bf16"]["fixed_selection_compression"]}
    ax1.annotate("HYPIC-LR16\n(20.4 MiB)", xy=(by9["passage_hypic_lr16_w8"]["gdn_total_mib_per_1k"], by9["passage_hypic_lr16_w8"]["kl_vs_dense_ref_mean"]),
                 xytext=(7.6, 0.088), fontsize=6.6, color="#145a32", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#145a32", "lw": 0.8})
    ax1.annotate("LinearKV\n(no P)", xy=(by9["passage_linearkv_w8"]["gdn_total_mib_per_1k"], by9["passage_linearkv_w8"]["kl_vs_dense_ref_mean"]),
                 xytext=(7.6, 0.25), fontsize=6.6, color="#555555",
                 arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.8})
    ax1.annotate("Page-LR16", xy=(by9["page256_lowrank16_int8"]["gdn_total_mib_per_1k"], by9["page256_lowrank16_int8"]["kl_vs_dense_ref_mean"]),
                 xytext=(105.0, 0.125), fontsize=6.6, color="#1b4f72", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#1b4f72", "lw": 0.8})
    ax1.annotate("Page-Scalar", xy=(by9["page256_scalar_int8"]["gdn_total_mib_per_1k"], by9["page256_scalar_int8"]["kl_vs_dense_ref_mean"]),
                 xytext=(33.5, 0.335), fontsize=6.5, color="#1b4f72",
                 arrowprops={"arrowstyle": "->", "color": "#1b4f72", "lw": 0.8})

    ax1.set_xscale("log")
    ax1.set_xlabel("Total GDN storage (MiB / 1k tokens, log scale)")
    ax1.set_ylabel("Mean KL vs. dense transport (nats)")
    ax1.set_title("(a) Compression Fidelity (Fixed Selection, N=40)")
    ax1.set_xlim(6.5, 310)
    ax1.set_ylim(-0.015, 0.385)
    ax1.grid(True, which="both", linestyle="--", alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.4, borderpad=0.25, labelspacing=0.22)

    # Panel (b): Separated State vs. Operator byte accounting (9B)
    cats = [
        ("Pg-256\nDense", "page256_dense_bf16"),
        ("Pg-256\nLR16", "page256_lowrank16_int8"),
        ("Pg-256\nNoGDN", "page256_nogdn_prop"),
        ("HYPIC\nDense", "passage_hypic_dense_w8"),
        ("HYPIC\nLR16", "passage_hypic_lr16_w8"),
        ("LinearKV\n(int8 U)", "passage_linearkv_w8"),
    ]
    xb = np.arange(len(cats))
    st_vals = [by9[k]["gdn_state_mib_per_1k"] for _, k in cats]
    op_vals = [by9[k]["gdn_operator_mib_per_1k"] for _, k in cats]
    ax2.bar(xb, st_vals, width=0.58, color="#5499c7", label="GDN Exit State ($U$ / conv)")
    ax2.bar(xb, op_vals, bottom=st_vals, width=0.58, color="#e67e22", label="GDN Propagator ($P$)")
    ax2.axhline(31.25, color="#c0392b", linestyle=":", linewidth=1.2, label="Full-Attn KV (31.25)")
    for i, (sv, ov) in enumerate(zip(st_vals, op_vals)):
        tot = sv + ov
        y_txt = 34.5 if tot < 31.25 else tot + 4.5
        ax2.text(i, y_txt, f"{tot:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([c[0] for c in cats], fontsize=7.2)
    ax2.set_ylabel("Auxiliary GDN memory (MiB / 1k tok)")
    ax2.set_title("(b) State vs. Operator Decomposition (9B)")
    ax2.set_ylim(0, 260)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.7, borderpad=0.28)

    fig.tight_layout(w_pad=1.3)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def make_fig3(exp2: dict[str, Any], exp3: dict[str, Any] | None, out_pdf: Path) -> None:
    """Fig 3: End-to-end bf16 H100 LongBench QA across 3 datasets & 3 models + isolated TTFT Pareto."""
    models = exp2.get("models", {})
    if not models:
        return
    has_exp3 = exp3 is not None and bool(exp3.get("models"))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), dpi=300)

    ds_list = [("hotpotqa", "HotpotQA"), ("2wikimqa", "2WikiMQA"), ("musique", "MuSiQue")]

    # Panels (a) & (b): Qwen3.5-4B and Qwen3.5-9B across datasets
    hybrid_arms = [
        ("Full-Prefill", "Full-Prefill", "#2c3e50"),
        ("LinearKV + Seam (w=32)", "LinearKV (w=32)", "#7f8c8d"),
        ("HYPIC-Dense (w=32)", "HYPIC-Dense", "#d35400"),
        ("HYPIC-LowRank16 (w=32)", "HYPIC-LR16", "#f39c12"),
        ("CacheBlend-style GDN (15%)", "CacheBlend (15%)", "#8e44ad"),
        ("QuerySelect-GDN (15%)", "QuerySelect (15%)", "#2471a3"),
        ("QuerySelect-GDN (25%)", "QuerySelect (25%)", "#1e8449"),
    ]
    for p_idx, (m_lbl, title) in enumerate((
        ("Qwen3.5-4B-bf16", "(a) Qwen3.5-4B (bf16 H100) — Multi-Hop F1"),
        ("Qwen3.5-9B-bf16", "(b) Qwen3.5-9B (bf16 H100) — Multi-Hop F1"),
    )):
        ax = axes[0, p_idx]
        mv = models.get(m_lbl, {}).get("datasets", {})
        avail_ds = [(dk, dl) for dk, dl in ds_list if dk in mv]
        if not avail_ds:
            ax.set_title(title + " (pending)")
            continue
        x = np.arange(len(avail_ds))
        n_a = len(hybrid_arms)
        w = 0.82 / n_a
        for a_i, (ak, albl, col) in enumerate(hybrid_arms):
            vals = [mv[dk]["arms"][ak]["f1_mean"] for dk, _ in avail_ds]
            ax.bar(x + (a_i - (n_a - 1) / 2.0) * w, vals, width=w, color=col, label=albl if p_idx == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([dl for _, dl in avail_ds])
        ax.set_ylabel("QA F1 (%)")
        ax.set_title(title)
        ax.set_ylim(0, 82)
        ax.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel (c): Pure-Transformer Qwen3-4B across datasets
    ax_c = axes[1, 0]
    mv_p = models.get("Qwen3-4B-bf16", {}).get("datasets", {})
    pure_arms = [
        ("Full-Prefill", "Full-Prefill", "#2c3e50"),
        ("Zero-Refresh", "Zero-Refresh", "#95a5a6"),
        ("EPIC-style Seam (w=32)", "EPIC (w=32)", "#d35400"),
        ("EPIC-style Wide Seam (15%)", "EPIC Wide (15%)", "#f39c12"),
        ("CacheBlend-style Page (15%)", "CacheBlend-Pg", "#8e44ad"),
        ("QuerySelect-Page (15%)", "QuerySelect (15%)", "#2471a3"),
        ("QuerySelect-Page (25%)", "QuerySelect (25%)", "#1e8449"),
    ]
    avail_p = [(dk, dl) for dk, dl in ds_list if dk in mv_p]
    if avail_p:
        xp = np.arange(len(avail_p))
        n_p = len(pure_arms)
        wp = 0.82 / n_p
        for a_i, (ak, albl, col) in enumerate(pure_arms):
            vals = [mv_p[dk]["arms"][ak]["f1_mean"] for dk, _ in avail_p]
            ax_c.bar(xp + (a_i - (n_p - 1) / 2.0) * wp, vals, width=wp, color=col, label=albl)
        ax_c.set_xticks(xp)
        ax_c.set_xticklabels([dl for _, dl in avail_p])
        ax_c.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.4, columnspacing=0.5, borderpad=0.25)
    ax_c.set_ylabel("QA F1 (%)")
    ax_c.set_title("(c) Qwen3-4B Pure-Transformer Control (bf16)")
    ax_c.set_ylim(0, 82)
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel (d): Dedicated H100 Warm TTFT Speedup (eager PyTorch HF) vs HotpotQA F1 Recovery (%)
    ax_d = axes[1, 1]
    if has_exp3:
        assert exp3 is not None
        plot_specs = [
            ("Qwen3-4B-bf16", "Pure Qwen3-4B", "#7f8c8d", "^", [
                ("Prefix-Only (d0)", "Pref", (-12, 6)),
                ("EPIC-style Seam (w=32)", "EPIC32", (10, 3)),
                ("QuerySelect-Page (15%)", "QS15", (3, 4)),
                ("QuerySelect-Page (25%)", "QS25", (-16, -11)),
            ]),
            ("Qwen3.5-4B-bf16", "Hybrid 3.5-4B", "#2471a3", "o", [
                ("Prefix-Only (d0)", "Pref", (-10, 6)),
                ("LinearKV + Seam (w=32)", "LKV32", (5, -8)),
                ("HYPIC-LowRank16 (w=32)", "HYP-LR", (4, 3)),
                ("QuerySelect-GDN (15%)", "QS15", (-27, 4)),
                ("QuerySelect-GDN (25%)", "QS25", (-10, 6)),
            ]),
            ("Qwen3.5-9B-bf16", "Hybrid 3.5-9B", "#1e8449", "s", [
                ("Prefix-Only (d0)", "Pref", (-8, 6)),
                ("LinearKV + Seam (w=32)", "LKV32", (-4, 6)),
                ("HYPIC-LowRank16 (w=32)", "HYP-LR", (5, -8)),
                ("QuerySelect-GDN (15%)", "QS15", (4, 3)),
                ("QuerySelect-GDN (25%)", "QS25", (-26, 2)),
            ]),
        ]
        for m_lbl, mlbl_short, col, mk, arm_pairs in plot_specs:
            if m_lbl not in exp3["models"] or m_lbl not in models:
                continue
            tm = exp3["models"][m_lbl]["arms"]
            ds_d = models[m_lbl]["datasets"]
            if "hotpotqa" not in ds_d:
                continue
            full_f1 = ds_d["hotpotqa"]["arms"]["Full-Prefill"]["f1_mean"]
            xs, ys, tags, offs = [], [], [], []
            for ak, tshort, off in arm_pairs:
                if ak in tm and ak in ds_d["hotpotqa"]["arms"]:
                    xs.append(tm[ak]["speedup_vs_full"])
                    ys.append(100.0 * ds_d["hotpotqa"]["arms"][ak]["f1_mean"] / max(full_f1, 1e-6))
                    tags.append(tshort)
                    offs.append(off)
            # Plot only PIC arms connected; plot Prefix-Only as hollow canary marker
            ax_d.plot(xs[1:], ys[1:], color=col, marker=mk, markersize=4.8, linewidth=1.3, linestyle="-", label=mlbl_short)
            ax_d.scatter([xs[0]], [ys[0]], facecolors="none", edgecolors=col, marker=mk, s=34, linewidths=1.2, zorder=5)
            for xi, yi, tg, off in zip(xs, ys, tags, offs):
                ax_d.annotate(tg, (xi, yi), xytext=off, textcoords="offset points", fontsize=6.1, color=col)
        ax_d.axvline(1.0, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.85)
        ax_d.axhline(100.0, color="#2c3e50", linestyle=":", linewidth=0.9, alpha=0.8)
        ax_d.text(1.01, 60.5, "Full-Prefill\n(1.0x)", fontsize=6.1, color="#c0392b", ha="left")
        ax_d.set_xlabel("Eager HF TTFT speedup vs. Full-Prefill (H100 bf16)")
        ax_d.set_ylabel("HotpotQA F1 recovery (% of Full)")
        ax_d.set_title("(d) Eager H100 TTFT vs. F1 (hollow = Prefix-d0)")
        ax_d.set_xlim(0.25, 1.22)
        ax_d.set_ylim(58, 108)
        ax_d.grid(True, linestyle="--", alpha=0.25)
        ax_d.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.4, borderpad=0.25)
    else:
        ax_d.set_title("(d) Isolated H100 Speedup (pending Exp3)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=True, framealpha=0.95,
        bbox_to_anchor=(0.5, 1.04), fontsize=7.0, columnspacing=0.8, handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.2, w_pad=1.1)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _configure_style()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "experiments" / "results"
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    exp1 = json.loads((res_dir / "exp1_v2_h100_bf16.json").read_text(encoding="utf-8"))
    make_fig1(exp1, fig_dir / "fig1_v2_causal_and_spectrum.pdf")
    make_fig2(exp1, fig_dir / "fig2_v2_compression_tradeoff.pdf")

    exp2_p = res_dir / "exp2_v2_h100_bf16.json"
    if exp2_p.exists():
        exp2 = json.loads(exp2_p.read_text(encoding="utf-8"))
    else:
        models: dict[str, Any] = {}
        for lbl in ("Qwen3-4B-bf16", "Qwen3.5-4B-bf16", "Qwen3.5-9B-bf16"):
            p = res_dir / f"exp2_v2_{lbl}.json"
            if p.exists():
                models[lbl] = json.loads(p.read_text(encoding="utf-8"))
        exp2 = {"models": models}
    exp3_p = res_dir / "exp3_v2_h100_timing.json"
    exp3 = json.loads(exp3_p.read_text(encoding="utf-8")) if exp3_p.exists() else None
    if exp2.get("models"):
        make_fig3(exp2, exp3, fig_dir / "fig3_v2_longbench_pareto.pdf")
    print("Generated LMF-KV v2 figures (TrueType-only, zero Type-3 fonts)")


if __name__ == "__main__":
    main()
