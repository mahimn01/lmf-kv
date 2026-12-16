"""Generate publication-grade vector figures for LMF-KV v2 (unquantized bfloat16 H100/H200).

Uses TrueType fonts exclusively (pdf.fonttype = 42, zero Type-3 fonts), 1:1 width sizing
against workshop_2027.sty (6.5 in), and blank PDF metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLANK_META = {"Creator": "", "Producer": "", "CreationDate": None}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_fig1(exp1: dict[str, Any], out_pdf: Path) -> None:
    """Fig 1: (a) Cache-substitution diagnostics (N=50/split); (b) 768-head active fraction (200 2Wiki passages)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.95), dpi=300, gridspec_kw={"width_ratios": [1.14, 1.0]})

    # Panel (a): Cache-substitution diagnostics (N=50 x 3 datasets x 2 models)
    groups = [
        ("4B\nHot", "Qwen3.5-4B-bf16", "hotpotqa"),
        ("4B\n2Wiki", "Qwen3.5-4B-bf16", "2wikimqa"),
        ("4B\nMuS", "Qwen3.5-4B-bf16", "musique"),
        ("9B\nHot", "Qwen3.5-9B-bf16", "hotpotqa"),
        ("9B\n2Wiki", "Qwen3.5-9B-bf16", "2wikimqa"),
        ("9B\nMuS", "Qwen3.5-9B-bf16", "musique"),
    ]
    x = np.arange(len(groups))
    w = 0.26

    arms = [
        ("Full-Prefill", "Full-Prefill", "#2c3e50"),
        ("Causal-ResetGDN-Only", "ResetGDN (seq. attn)", "#d35400"),
        ("Causal-BlockAttn-Only", "IsolatedKV-Splice", "#2471a3"),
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
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax1.set_ylabel("QA F1 (%) ± 95% CI")
    ax1.set_title("(a) Cache-Substitution Diagnostics (N=50)")
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax1.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.95, fontsize=7.8, borderpad=0.22, labelspacing=0.18, bbox_to_anchor=(0.57, 1.00))

    # Panel (b): Per-layer active-head fraction across 24 GDN layers (200 2Wiki passages)
    lin_layers = np.arange(1, 25)
    sp4 = exp1["models"]["Qwen3.5-4B-bf16"]["spectrum_200_passages"]
    sp9 = exp1["models"]["Qwen3.5-9B-bf16"]["spectrum_200_passages"]
    ax2.plot(
        lin_layers,
        [100.0 * v for v in sp4["page_256"]["per_layer_active_frac_ge_1e-2"]],
        color="#2980b9", linestyle="-", marker="o", markersize=2.8, linewidth=1.35, label="4B Page",
    )
    ax2.plot(
        lin_layers,
        [100.0 * v for v in sp9["page_256"]["per_layer_active_frac_ge_1e-2"]],
        color="#154360", linestyle="--", marker="s", markersize=2.6, linewidth=1.35, label="9B Page",
    )
    ax2.plot(
        lin_layers,
        [100.0 * v for v in sp4["passage_tail_w8"]["per_layer_active_frac_ge_1e-2"]],
        color="#e67e22", linestyle="-", marker="^", markersize=2.8, linewidth=1.35, label="4B Tail",
    )
    ax2.plot(
        lin_layers,
        [100.0 * v for v in sp9["passage_tail_w8"]["per_layer_active_frac_ge_1e-2"]],
        color="#935116", linestyle=":", marker="v", markersize=2.6, linewidth=1.45, label="9B Tail",
    )
    ax2.axhline(50.0, color="#666666", linestyle=":", linewidth=0.9, alpha=0.8)
    ax2.text(
        1.2, 4.5, "50.1–56.4% < 0.01 (res. skipped;\nfp16 gamma kept; 200 2Wiki)",
        fontsize=7.6, bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8f9f9", "edgecolor": "#cccccc", "alpha": 0.95},
    )
    ax2.set_xlabel("GDN layer index (1..24)")
    ax2.set_ylabel("Active heads ≥ 0.01 RMS (%)")
    ax2.set_title("(b) 768-Head Active Fraction")
    ax2.set_xlim(0.5, 24.5)
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(True, linestyle="--", alpha=0.25)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=7.6, columnspacing=0.5, handlelength=1.4, borderpad=0.2)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(out_pdf, bbox_inches="tight", metadata=BLANK_META)
    plt.close(fig)


def make_fig2(exp1: dict[str, Any], exp2: dict[str, Any], geom: dict[str, Any], out_pdf: Path) -> None:
    """Fig 2: (a) Compatible 11-config Exp1 compression sweep (disputed row excluded); (b) Complete storage ledger on 9B."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.95), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): 11 source-compatible Exp1 configs (disputed passage_linearkv_w8 withdrawn!)
    for m_lbl, col_pg, col_hyp, mk in (
        ("Qwen3.5-4B-bf16", "#2980b9", "#27ae60", "o"),
        ("Qwen3.5-9B-bf16", "#154360", "#145a32", "s"),
    ):
        by_c = {r["config"]: r for r in exp1["models"][m_lbl]["fixed_selection_compression"]}
        # Rank curve: Dense -> LR32 -> LR16 -> LR8 -> LR4 (5 connected rank-compression modes)
        pg_order = ["page256_dense_bf16", "page256_lowrank32_int8", "page256_lowrank16_int8", "page256_lowrank8_int8", "page256_lowrank4_int8"]
        px = [by_c[c]["gdn_total_mib_per_1k"] for c in pg_order]
        py = [by_c[c]["kl_vs_dense_ref_mean"] for c in pg_order]
        tag = "4B" if "4B" in m_lbl else "9B"
        ax1.plot(px, py, color=col_pg, marker=mk, markersize=4.2, linewidth=1.35, linestyle="-" if tag == "4B" else "--", label=f"{tag} Page (vs Pg-D)")
        # Unconnected zero-residual / zero-P page modes (do not imply interpolated rank trajectory)
        sc_c = by_c["page256_scalar_int8"]
        ax1.scatter(
            [sc_c["gdn_total_mib_per_1k"]], [sc_c["kl_vs_dense_ref_mean"]],
            facecolors="none", edgecolors=col_pg, marker=mk, s=34, linewidths=1.35, zorder=6,
            label=f"{tag} Pg Scalar",
        )
        ng_c = by_c["page256_nogdn_prop"]
        ax1.scatter(
            [ng_c["gdn_total_mib_per_1k"]], [ng_c["kl_vs_dense_ref_mean"]],
            color=col_pg, marker="x" if tag == "4B" else "+", s=40, linewidths=1.45, zorder=6,
            label=f"{tag} Pg NoGDN",
        )

        # 4 passage-tail modes: Dense -> LR32 -> LR16 -> LR8 (all 11 compatible modes plotted!)
        hy_order = ["passage_hypic_dense_w8", "passage_hypic_lr32_w8", "passage_hypic_lr16_w8", "passage_hypic_lr8_w8"]
        hx = [by_c[c]["gdn_total_mib_per_1k"] for c in hy_order]
        hy = [by_c[c]["kl_vs_dense_ref_mean"] for c in hy_order]
        ax1.plot(hx, hy, color=col_hyp, marker=mk, markersize=4.4, linewidth=1.45, linestyle="-" if tag == "4B" else "--", label=f"{tag} Tail (vs T-D)")

    ax1.axvline(31.25, color="#c0392b", linestyle=":", linewidth=1.2)
    ax1.text(28.5, 0.275, "KV\n31.25", ha="right", fontsize=7.8, color="#c0392b", fontweight="bold")

    by9 = {r["config"]: r for r in exp1["models"]["Qwen3.5-9B-bf16"]["fixed_selection_compression"]}
    ax1.annotate("Tail LR8/16", xy=(by9["passage_hypic_lr16_w8"]["gdn_total_mib_per_1k"], by9["passage_hypic_lr16_w8"]["kl_vs_dense_ref_mean"]),
                 xytext=(10.5, 0.145), fontsize=7.6, color="#145a32", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#145a32", "lw": 0.9})
    ax1.annotate("Pg LR16", xy=(by9["page256_lowrank16_int8"]["gdn_total_mib_per_1k"], by9["page256_lowrank16_int8"]["kl_vs_dense_ref_mean"]),
                 xytext=(98.0, 0.145), fontsize=7.6, color="#154360", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#154360", "lw": 0.9})

    ax1.set_xscale("log")
    ax1.set_xlabel("Active GDN payload (MiB/1k, log)")
    ax1.set_ylabel("Mean KL vs. own dense ref")
    ax1.set_title("(a) Compression Sweep (All 11 Valid Modes)")
    ax1.set_xlim(10.0, 520.0)
    ax1.set_ylim(-0.015, 0.39)
    ax1.grid(True, which="both", linestyle="--", alpha=0.22)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.9, borderpad=0.2, labelspacing=0.16)

    # Panel (b): Complete storage ledger on 9B showing exact U vs Conv vs P vs arbitrary-order S
    e1g = geom["exp1_2wiki_n40"]
    sp9 = geom["exp2_splits"]["Qwen3.5"]
    hp9 = exp2["models"]["Qwen3.5-9B-bf16"]["datasets"]["hotpotqa"]["arms"]["HYPIC-LowRank16 (w=32)"]
    tw9 = exp2["models"]["Qwen3.5-9B-bf16"]["datasets"]["2wikimqa"]["arms"]["HYPIC-LowRank16 (w=32)"]
    # Exact U and Conv1d from passage counts (>32 tok for U_tail; all passages for exit_conv)
    tw_u = sp9["2wikimqa"]["n_passages_gt_32"] * 12.1875 * 1000.0 / sp9["2wikimqa"]["total_doc_tokens"]
    tw_c = sp9["2wikimqa"]["n_passages"] * 1.5 * 1000.0 / sp9["2wikimqa"]["total_doc_tokens"]
    hp_u = sp9["hotpotqa"]["n_passages_gt_32"] * 12.1875 * 1000.0 / sp9["hotpotqa"]["total_doc_tokens"]
    hp_c = sp9["hotpotqa"]["n_passages"] * 1.5 * 1000.0 / sp9["hotpotqa"]["total_doc_tokens"]

    bars = [
        ("Exp1\nPg-LR16", e1g["page_u_int8_mib_per_1k"], e1g["page_conv_mib_per_1k"], by9["page256_lowrank16_int8"]["gdn_operator_mib_per_1k"], 0.0),
        ("Exp2 2W\nActive", tw_u, tw_c, tw9["gdn_operator_mib_per_1k"], 0.0),
        ("Exp2 2W\n+Arb S", tw_u, tw_c, tw9["gdn_operator_mib_per_1k"], sp9["2wikimqa"]["arbitrary_all_s_mib_per_1k"]),
        ("Exp2 Hot\nActive", hp_u, hp_c, hp9["gdn_operator_mib_per_1k"], 0.0),
        ("Exp2 Hot\n+Arb S", hp_u, hp_c, hp9["gdn_operator_mib_per_1k"], sp9["hotpotqa"]["arbitrary_all_s_mib_per_1k"]),
    ]
    xb = np.arange(len(bars))
    u_v = np.array([b[1] for b in bars])
    c_v = np.array([b[2] for b in bars])
    p_v = np.array([b[3] for b in bars])
    s_v = np.array([b[4] for b in bars])
    ax2.bar(xb, u_v, width=0.56, color="#2980b9", label="Additive U (int8)")
    ax2.bar(xb, c_v, bottom=u_v, width=0.56, color="#85c1e9", label="Conv1d (bf16)")
    ax2.bar(xb, p_v, bottom=u_v + c_v, width=0.56, color="#e67e22", label="Propagator P")
    ax2.bar(xb, s_v, bottom=u_v + c_v + p_v, width=0.56, color="#c0392b", hatch="//", edgecolor="#78281f", linewidth=0.5, label="Arb.-order S (bf16)")
    ax2.axhline(31.25, color="#2c3e50", linestyle=":", linewidth=1.2, label="Attn KV ref (31.25)")
    for i, tot in enumerate(u_v + c_v + p_v + s_v):
        y_off = 0.9 if i == 4 else 1.8
        ax2.text(i, tot + y_off, f"{tot:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=7.0)
    ax2.set_ylabel("GDN storage (MiB / 1k tok)")
    ax2.set_title("(b) 9B Storage Ledger (U vs. P vs. S)")
    ax2.set_ylim(0, 102)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.8, borderpad=0.2, labelspacing=0.15, columnspacing=0.45, handletextpad=0.3)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(out_pdf, bbox_inches="tight", metadata=BLANK_META)
    plt.close(fig)


def make_fig3(exp2: dict[str, Any], exp3: dict[str, Any] | None, res_dir: Path, out_pdf: Path) -> None:
    """Fig 3: End-to-end bf16 LongBench F1 + matched N=25 eager H100 TTFT scatter (no connecting lines)."""
    models = exp2.get("models", {})
    if not models:
        return
    has_exp3 = exp3 is not None and bool(exp3.get("models"))
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.85), dpi=300)

    ds_list = [("hotpotqa", "Hotpot"), ("2wikimqa", "2Wiki"), ("musique", "MuSiQue")]

    # Panels (a) & (b): Qwen3.5-4B and Qwen3.5-9B across datasets
    hybrid_arms = [
        ("Full-Prefill", "Full-Prefill", "#2c3e50"),
        ("LinearKV + Seam (w=32)", "Exit-Overw. (w=32)", "#7f8c8d"),
        ("HYPIC-Dense (w=32)", "HYPIC-Dense", "#d35400"),
        ("HYPIC-LowRank16 (w=32)", "HYPIC-LR16", "#f39c12"),
        ("CacheBlend-style GDN (15%)", "EntryProbe (15%)", "#8e44ad"),
        ("QuerySelect-GDN (15%)", "QuerySelect (15%)", "#2471a3"),
        ("QuerySelect-GDN (25%)", "QuerySelect (25%)", "#1e8449"),
    ]
    for p_idx, (m_lbl, title) in enumerate((
        ("Qwen3.5-4B-bf16", "(a) Qwen3.5-4B — LongBench F1"),
        ("Qwen3.5-9B-bf16", "(b) Qwen3.5-9B — LongBench F1"),
    )):
        ax = axes[0, p_idx]
        mv = models.get(m_lbl, {}).get("datasets", {})
        x = np.arange(len(ds_list))
        n_a = len(hybrid_arms)
        w = 0.82 / n_a
        for a_i, (ak, albl, col) in enumerate(hybrid_arms):
            vals = [mv[dk]["arms"][ak]["f1_mean"] for dk, _ in ds_list]
            ax.bar(x + (a_i - (n_a - 1) / 2.0) * w, vals, width=w, color=col, label=albl if p_idx == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([dl for _, dl in ds_list], fontsize=8.2)
        ax.set_ylabel("QA F1 (%)")
        ax.set_title(title)
        ax.set_ylim(0, 80)
        ax.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel (c): Pure-Transformer Qwen3-4B across datasets
    ax_c = axes[1, 0]
    mv_p = models.get("Qwen3-4B-bf16", {}).get("datasets", {})
    pure_arms = [
        ("Full-Prefill", "Full-Prefill", "#2c3e50"),
        ("Zero-Refresh", "Zero-Refr.", "#95a5a6"),
        ("EPIC-style Seam (w=32)", "Seam (w=32)", "#d35400"),
        ("EPIC-style Wide Seam (15%)", "Wide (15%)", "#f39c12"),
        ("CacheBlend-style Page (15%)", "Probe (15%)", "#8e44ad"),
        ("QuerySelect-Page (15%)", "QS (15%)", "#2471a3"),
        ("QuerySelect-Page (25%)", "QS (25%)", "#1e8449"),
    ]
    xp = np.arange(len(ds_list))
    n_p = len(pure_arms)
    wp = 0.82 / n_p
    for a_i, (ak, albl, col) in enumerate(pure_arms):
        vals = [mv_p[dk]["arms"][ak]["f1_mean"] for dk, _ in ds_list]
        ax_c.bar(xp + (a_i - (n_p - 1) / 2.0) * wp, vals, width=wp, color=col, label=albl)
    ax_c.set_xticks(xp)
    ax_c.set_xticklabels([dl for _, dl in ds_list], fontsize=8.2)
    ax_c.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=7.5, columnspacing=0.45, borderpad=0.2)
    ax_c.set_ylabel("QA F1 (%)")
    ax_c.set_title("(c) Qwen3-4B Pure Control (bf16)")
    ax_c.set_ylim(0, 80)
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel (d): Independent scatter of eager H100 TTFT speedup vs matched N=25 HotpotQA F1 recovery (NO connecting lines!)
    ax_d = axes[1, 1]
    if has_exp3:
        assert exp3 is not None
        # Compute matched N=25 HotpotQA subset (q_idx 1..25) directly from Exp2 JSONL rows
        sub25_rec: dict[str, dict[str, float]] = {}
        for m_lbl in ("Qwen3-4B-bf16", "Qwen3.5-4B-bf16", "Qwen3.5-9B-bf16"):
            rp = res_dir / f"exp2_v2_{m_lbl}_rows.jsonl"
            by_arm: dict[str, list[float]] = {}
            for ln in rp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r["dataset"] == "hotpotqa" and 1 <= int(r["q_idx"]) <= 25:
                    by_arm.setdefault(r["arm"], []).append(r["f1"] * 100.0)
            f_full = float(np.mean(by_arm["Full-Prefill"]))
            sub25_rec[m_lbl] = {a: 100.0 * float(np.mean(vs)) / max(f_full, 1e-6) for a, vs in by_arm.items()}

        # True Full-Prefill reference point at (1.0, 100.0)
        ax_d.scatter([1.0], [100.0], color="#c0392b", marker="*", s=60, zorder=6, label="Full (1.0x)")

        plot_specs = [
            ("Qwen3-4B-bf16", "Pure 3-4B", "#7f8c8d", "^", [
                ("Prefix-Only (d0)", "P", (5, -9)),
                ("EPIC-style Seam (w=32)", "S32", (5, 3)),
                ("QuerySelect-Page (15%)", "Q15", (-8, 6)),
                ("QuerySelect-Page (25%)", "Q25", (-24, -4)),
            ]),
            ("Qwen3.5-4B-bf16", "Hyb 3.5-4B", "#2471a3", "o", [
                ("Prefix-Only (d0)", "P", (-10, 5)),
                ("LinearKV + Seam (w=32)", "EO", (5, 1)),
                ("HYPIC-LowRank16 (w=32)", "LR", (5, -4)),
                ("QuerySelect-GDN (15%)", "Q15", (-23, -7)),
                ("QuerySelect-GDN (25%)", "Q25", (5, 3)),
            ]),
            ("Qwen3.5-9B-bf16", "Hyb 3.5-9B", "#1e8449", "s", [
                ("Prefix-Only (d0)", "P", (5, 5)),
                ("LinearKV + Seam (w=32)", "EO", (5, -4)),
                ("HYPIC-LowRank16 (w=32)", "LR", (-18, 3)),
                ("QuerySelect-GDN (15%)", "Q15", (5, -3)),
                ("QuerySelect-GDN (25%)", "Q25", (-22, 4)),
            ]),
        ]
        for m_lbl, mlbl_short, col, mk, arm_pairs in plot_specs:
            tm = exp3["models"][m_lbl]["arms"]
            rec_m = sub25_rec[m_lbl]
            # Prefix-Only as hollow marker; PIC arms as filled independent scatter points
            px0, py0 = tm["Prefix-Only (d0)"]["speedup_vs_full"], rec_m["Prefix-Only (d0)"]
            ax_d.scatter([px0], [py0], facecolors="none", edgecolors=col, marker=mk, s=19, linewidths=1.15, zorder=5)
            ax_d.annotate("P", (px0, py0), xytext=arm_pairs[0][2], textcoords="offset points", fontsize=7.4, color=col)
            xs, ys = [], []
            for ak, tshort, off in arm_pairs[1:]:
                xi, yi = tm[ak]["speedup_vs_full"], rec_m[ak]
                xs.append(xi)
                ys.append(yi)
                ax_d.annotate(tshort, (xi, yi), xytext=off, textcoords="offset points", fontsize=7.4, color=col)
            ax_d.scatter(xs, ys, color=col, marker=mk, s=19, zorder=4, label=mlbl_short)

        ax_d.axvline(1.0, color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.8)
        ax_d.axhline(100.0, color="#2c3e50", linestyle=":", linewidth=0.85, alpha=0.75)
        ax_d.set_xlabel("Eager HF speedup vs. Full (H100)")
        ax_d.set_ylabel("Hotpot F1 recov. (N=25, %)")
        ax_d.set_title("(d) Eager TTFT vs. N=25 F1 (hollow=d0)")
        ax_d.set_xlim(0.24, 1.18)
        ax_d.set_ylim(33, 112)
        ax_d.grid(True, linestyle="--", alpha=0.25)
        ax_d.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, fontsize=7.1, columnspacing=0.4, handletextpad=0.18, borderpad=0.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=True, framealpha=0.95,
        bbox_to_anchor=(0.5, 1.045), fontsize=7.6, columnspacing=0.65, handletextpad=0.35,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.935), h_pad=1.25, w_pad=1.0)
    fig.savefig(out_pdf, bbox_inches="tight", metadata=BLANK_META)
    plt.close(fig)


def main() -> None:
    _configure_style()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "experiments" / "results"
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    exp1 = json.loads((res_dir / "exp1_v2_h100_bf16.json").read_text(encoding="utf-8"))
    exp2 = json.loads((res_dir / "exp2_v2_h100_bf16.json").read_text(encoding="utf-8"))
    exp3 = json.loads((res_dir / "exp3_v2_h100_timing.json").read_text(encoding="utf-8"))
    geom = json.loads((res_dir / "exp2_geometry_manifest.json").read_text(encoding="utf-8"))

    make_fig1(exp1, fig_dir / "fig1_v2_causal_and_spectrum.pdf")
    make_fig2(exp1, exp2, geom, fig_dir / "fig2_v2_compression_tradeoff.pdf")
    make_fig3(exp2, exp3, res_dir, fig_dir / "fig3_v2_longbench_pareto.pdf")
    print("Generated LMF-KV v2 figures (TrueType-only, zero Type-3 fonts, blank metadata)")


if __name__ == "__main__":
    main()
