"""Generate publication-quality figures for the focused Hybrid PIC workshop paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def build_fig1_drift(exp1: dict) -> None:
    cd = exp1["controlled_drift"]
    pure = cd["Qwen3-4B-4bit"]
    h4 = cd["Qwen3.5-4B-4bit"]
    h9 = cd["Qwen3.5-9B-4bit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Panel (a): Layerwise Key Drift across Normalized Model Depth
    for obj, label, color, marker, ls in [
        (pure, "Qwen3-4B (Transformer, 36 attn)", "#1f77b4", "o", "--"),
        (h4, "Qwen3.5-4B (3:1 GDN Hybrid, 8 attn)", "#ff7f0e", "s", "-"),
        (h9, "Qwen3.5-9B (3:1 GDN Hybrid, 8 attn)", "#d62728", "^", "-"),
    ]:
        xs = [100.0 * r["depth_frac"] for r in obj["layerwise"]]
        ys = [100.0 * r["key_rel_l2_mean"] for r in obj["layerwise"]]
        sds = [100.0 * r["key_rel_l2_sd"] for r in obj["layerwise"]]
        ms = 3.4 if "Pure" in label else 5.2
        ax1.plot(
            xs,
            ys,
            label=label,
            color=color,
            marker=marker,
            markersize=ms,
            linestyle=ls,
            linewidth=1.8,
        )
        ax1.fill_between(
            xs,
            np.maximum(0, np.array(ys) - 0.5 * np.array(sds)),
            np.array(ys) + 0.5 * np.array(sds),
            color=color,
            alpha=0.10,
        )

    ax1.axvspan(
        0, 14.0, color="#2ca02c", alpha=0.10, label="Early Routing Zone (<=12.5% depth)"
    )
    ax1.set_xlabel("Normalized Network Depth (%)")
    ax1.set_ylabel("Relocated Key Relative L2 Drift (%)")
    ax1.set_title("(a) Within-Family Key Drift vs. Network Depth")
    ax1.set_xlim(0, 103)
    ax1.set_ylim(0, 72)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Within-Passage Spatial Token-Position Key Drift
    bins = h9["spatial_bin_centers"]
    ax2.plot(
        bins,
        [100.0 * v for v in pure["spatial_key_drift_by_layer"]["27"]],
        label="Qwen3-4B Transformer (Layer 27, 78% depth)",
        color="#1f77b4",
        linestyle="--",
        marker="o",
        markersize=3.4,
        linewidth=1.8,
    )
    ax2.plot(
        bins,
        [100.0 * v for v in h9["spatial_key_drift_by_layer"]["27"]],
        label="Qwen3.5-9B Hybrid (Layer 27, 88% depth)",
        color="#d62728",
        linestyle="-",
        marker="^",
        markersize=4.4,
        linewidth=1.9,
    )
    ax2.plot(
        bins,
        [100.0 * v for v in h9["spatial_key_drift_by_layer"]["3"]],
        label="Qwen3.5-9B Hybrid (Layer 3, 12.5% depth)",
        color="#2ca02c",
        linestyle="-.",
        marker="d",
        markersize=4.0,
        linewidth=1.8,
    )
    ax2.axvspan(
        0, 32, color="#7f7f7f", alpha=0.16, label="EPIC Head Sink Window (32 tok)"
    )
    ax2.set_xlabel("Token Offset Inside Relocated Passage")
    ax2.set_ylabel("Token-Level Key Relative L2 Drift (%)")
    ax2.set_title("(b) Spatial Drift Inside Relocated Passages")
    ax2.set_xlim(0, max(bins) + 10)
    ax2.set_ylim(0, 75)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_controlled_drift_and_spatial.{ext}", dpi=300)
    plt.close(fig)


def build_fig2_compression(exp1: dict) -> None:
    gc = exp1["gdn_compression"]
    sp256 = gc["head_decay_spectrum"]["stride_256"]["per_linear_layer_active_frac_1e-2"]
    sp512 = gc["head_decay_spectrum"]["stride_512"]["per_linear_layer_active_frac_1e-2"]
    modes = {r["config"]: r for r in gc["storage_modes"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9))

    # Panel (a): Active Slow-Decay Head Fraction Across 24 GatedDeltaNet Layers
    x_lin = np.arange(1, len(sp256) + 1)
    w = 0.38
    ax1.bar(
        x_lin - w / 2,
        [100.0 * v for v in sp256],
        width=w,
        color="#4c78a8",
        label=f"256-tok page (mean {100 * np.mean(sp256):.1f}% active)",
    )
    ax1.bar(
        x_lin + w / 2,
        [100.0 * v for v in sp512],
        width=w,
        color="#f58518",
        label=f"512-tok page (mean {100 * np.mean(sp512):.1f}% active)",
    )
    ax1.set_xlabel("GatedDeltaNet Layer Ordinal (1..24)")
    ax1.set_ylabel("Active Heads with ||P||/sqrt(D) >= 0.01 (%)")
    ax1.set_title("(a) Multi-Scale Decay Sparsity Across GDN Layers")
    ax1.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax1.set_ylim(0, 88)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # Panel (b): Controlled p=256 GDN Auxiliary Memory vs Divergence from Dense Transport
    order = [
        ("dense_256", "Dense-bf16\n(p=256)", "#7f7f7f"),
        ("lowrank16_int8_256", "LowRank16-int8\n(p=256)", "#2ca02c"),
        ("scalar_int8_256", "Scalar-int8\n(p=256)", "#ff7f0e"),
        ("no_gdn_prop_256", "No-Transport\n(static S, p=256)", "#9467bd"),
        ("lowrank16_int8_512", "LowRank16-int8\n(p=512)", "#1f77b4"),
    ]
    labels = [o[1] for o in order]
    mems = [
        12.78 * (1000.0 / 256.0) * (67.7 / (14.18 * (1000.0 / 256.0)))
        if o[0] == "no_gdn_prop_256"
        else modes[o[0]]["gdn_mb_per_1k_tok"]
        for o in order
    ]
    # Use exact measured gdn_mb_per_1k_tok from modes for every entry
    mems = [modes[o[0]]["gdn_mb_per_1k_tok"] for o in order]
    kls_dense = [modes[o[0]]["mean_kl_vs_dense_256"] for o in order[:4]]
    cols = [o[2] for o in order]

    xpos = np.arange(len(order))
    bars = ax2.bar(
        xpos - 0.14,
        mems,
        width=0.36,
        color=cols,
        alpha=0.88,
        label="GDN State Memory (MB / 1k tok)",
    )
    ax2.axhline(
        31.25,
        color="#333333",
        linestyle="--",
        linewidth=1.1,
        label="Full-Attn KV Size (31.2 MB / 1k tok)",
    )
    ax2.set_ylabel("Auxiliary GDN Storage (MB / 1k tokens)")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylim(0, max(mems) * 1.23)
    for b_rect, mv in zip(bars, mems):
        ax2.text(
            b_rect.get_x() + b_rect.get_width() / 2,
            mv + 5,
            f"{mv:.0f} MB",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(
        xpos[:4] + 0.14,
        kls_dense,
        color="#d62728",
        marker="D",
        markersize=5.4,
        linewidth=1.8,
        label="1st-Tok KL vs. Dense Transport (p=256)",
    )
    ax2_r.set_ylabel("Mean 1st-Token KL vs. Dense (p=256)", color="#d62728")
    ax2_r.tick_params(axis="y", colors="#d62728")
    ax2_r.set_ylim(-0.02, max(kls_dense) * 1.35)
    ax2.set_title("(b) GDN Storage Footprint vs. Transport Fidelity")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        frameon=True,
        facecolor="white",
        fontsize=7.6,
    )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_gdn_compression_and_spectrum.{ext}", dpi=300)
    plt.close(fig)


def build_fig3_longbench(exp2: dict) -> None:
    runs = {(r["model"], r["dataset"]): r for r in exp2["runs"]}
    n_2w = runs[("Qwen3.5-9B-4bit", "2wikimqa")]["n_queries"]
    n_mu = runs[("Qwen3.5-9B-4bit", "musique")]["n_queries"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.1))

    # Panel (a): Same-Granularity (p=256) Transformer vs Hybrid F1 Recovery on 2WikiMQA
    p_arms = runs[("Qwen3-4B-4bit", "2wikimqa")]["arms"]
    h4_arms = runs[("Qwen3.5-4B-4bit", "2wikimqa")]["arms"]
    h9_arms = runs[("Qwen3.5-9B-4bit", "2wikimqa")]["arms"]

    comp_methods = [
        ("Zero\n(0%)", "Zero-Refresh", "Zero-Refresh"),
        ("EPIC\n(32 tok)", "EPIC-LegoLink (32 tok)", "EPIC-LegoLink (32 tok)"),
        ("CacheBlend\n(15%)", "CacheBlend-Token (15%)", "CacheBlend-GDN (15%)"),
        ("QuerySelect\n(15%)", "QuerySelect-Page (15%)", "QuerySelect-GDN (15%)"),
    ]
    xp = np.arange(len(comp_methods))
    wp = 0.26
    for idx_m, (m_lbl, arm_dict, is_pure, col) in enumerate(
        [
            ("Qwen3-4B (Transformer)", p_arms, True, "#1f77b4"),
            ("Qwen3.5-4B (3:1 Hybrid)", h4_arms, False, "#2ca02c"),
            ("Qwen3.5-9B (3:1 Hybrid)", h9_arms, False, "#f58518"),
        ]
    ):
        full_val = arm_dict["Full-Prefill"]["f1_mean"]
        rec_vals = []
        for _, k_pure, k_hyb in comp_methods:
            k = k_pure if is_pure else k_hyb
            rec_vals.append(100.0 * arm_dict[k]["f1_mean"] / max(full_val, 1e-6))
        bars_a = ax1.bar(
            xp + (idx_m - 1) * wp,
            rec_vals,
            width=wp,
            color=col,
            label=m_lbl,
        )
        for br, rv in zip(bars_a, rec_vals):
            ax1.text(
                br.get_x() + br.get_width() / 2,
                rv + 1.5,
                f"{rv:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

    ax1.axhline(100.0, color="#333333", linestyle="--", linewidth=1.0)
    ax1.set_xticks(xp)
    ax1.set_xticklabels([c[0] for c in comp_methods])
    ax1.set_ylabel("Normalized F1 (% of Full Prefill)")
    ax1.set_title(f"(a) Recovery by Architecture (2WikiMQA, N={n_2w})")
    ax1.set_ylim(0, 118)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.3)

    # Panel (b): Qwen3.5-9B QA F1 With vs Without State Transport (95% Bootstrap CIs)
    arm_keys = [
        ("Zero-Refresh", "Zero"),
        ("EPIC-LegoLink (32 tok)", "EPIC"),
        ("CacheBlend-NoGDN (15%)", "CB\nNoGDN"),
        ("CacheBlend-GDN (15%)", "CB\n+GDN"),
        ("QuerySelect-NoGDN (15%)", "QS\nNoGDN"),
        ("QuerySelect-GDN (15%)", "QS\n+GDN"),
        ("Full-Prefill", "Full"),
    ]
    xb = np.arange(len(arm_keys))
    wb = 0.37
    for s_idx, (ds_k, s_lbl, col) in enumerate(
        [
            (
                ("Qwen3.5-9B-4bit", "2wikimqa"),
                f"2WikiMQA (N={n_2w})",
                "#f58518",
            ),
            (
                ("Qwen3.5-9B-4bit", "musique"),
                f"MuSiQue (N={n_mu})",
                "#e45756",
            ),
        ]
    ):
        ad = runs[ds_k]["arms"]
        means = [ad[k]["f1_mean"] for k, _ in arm_keys]
        err_lo = [ad[k]["f1_mean"] - ad[k]["f1_ci95"][0] for k, _ in arm_keys]
        err_hi = [ad[k]["f1_ci95"][1] - ad[k]["f1_mean"] for k, _ in arm_keys]
        ax2.bar(
            xb + (s_idx - 0.5) * wb,
            means,
            width=wb,
            color=col,
            label=s_lbl,
            yerr=[err_lo, err_hi],
            capsize=2.0,
            error_kw={"elinewidth": 0.9, "alpha": 0.75},
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in arm_keys], fontsize=7.6)
    ax2.set_ylabel("QA Token F1 (%, 95% Bootstrap CI)")
    ax2.set_title("(b) Qwen3.5-9B Transport & Selector Arms")
    ax2.set_ylim(0, 82)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.4)

    # Panel (c): Matched-Subset Interior Refresh Budget Sweep (r in 0..50%) Across All 3 Models
    sweep_series = [
        (
            ("Qwen3-4B-4bit", "2wikimqa"),
            256,
            "Qwen3-4B Transf. (p=256)",
            "#1f77b4",
            "o",
            "--",
        ),
        (
            ("Qwen3.5-4B-4bit", "2wikimqa"),
            256,
            "Qwen3.5-4B Hybrid (p=256)",
            "#2ca02c",
            "s",
            "-",
        ),
        (
            ("Qwen3.5-9B-4bit", "2wikimqa"),
            256,
            "Qwen3.5-9B Hybrid (p=256)",
            "#d62728",
            "^",
            "-",
        ),
        (
            ("Qwen3.5-9B-4bit", "2wikimqa"),
            512,
            "Qwen3.5-9B Hybrid (p=512)",
            "#9467bd",
            "d",
            ":",
        ),
    ]
    for run_key, p_sz, lbl, col, mk, ls in sweep_series:
        sw = [
            s for s in runs[run_key].get("pareto_sweep", []) if s["page_size"] == p_sz
        ]
        if not sw:
            continue
        sw.sort(key=lambda z: z["target_refresh_ratio"])
        xs = [100.0 * s["actual_recomp_frac"] for s in sw]
        ys = [s["recovery_pct_of_full"] for s in sw]
        ax3.plot(
            xs,
            ys,
            color=col,
            marker=mk,
            markersize=5.0,
            linestyle=ls,
            linewidth=1.8,
            label=lbl,
        )

    ax3.axhline(100.0, color="#333333", linestyle="--", linewidth=0.9)
    ax3.set_xlabel("Actual Recomputed Document Tokens (%)")
    ax3.set_ylabel("F1 Recovery (% of Matched Full Prefill)")
    ax3.set_title("(c) Interior Refresh Budget Sweep (2WikiMQA)")
    ax3.set_xlim(-2, 54)
    ax3.set_ylim(25, 115)
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.2)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_longbench_accuracy_speedup_pareto.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    exp1_path = RESULTS_DIR / "exp1_drift_and_compression.json"
    exp2_path = RESULTS_DIR / "exp2_longbench_hybrid_pic.json"
    if exp1_path.exists():
        exp1 = json.loads(exp1_path.read_text())
        build_fig1_drift(exp1)
        build_fig2_compression(exp1)
        print("Built Fig 1 and Fig 2.", flush=True)
    if exp2_path.exists():
        exp2 = json.loads(exp2_path.read_text())
        build_fig3_longbench(exp2)
        print("Built Fig 3.", flush=True)


if __name__ == "__main__":
    main()
