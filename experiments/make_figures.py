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
        (pure, "Qwen3-4B (Pure Transformer, 36 attn)", "#1f77b4", "o", "--"),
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
    ax1.set_title("(a) Controlled Within-Family Key Drift vs. Depth")
    ax1.set_xlim(0, 103)
    ax1.set_ylim(0, 72)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Within-Passage Spatial Token-Position Key Drift
    bins = h9["spatial_bin_centers"]
    ax2.plot(
        bins,
        [100.0 * v for v in pure["spatial_key_drift_by_layer"]["27"]],
        label="Qwen3-4B Pure (Layer 27, 78% depth)",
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
        0, 16, color="#7f7f7f", alpha=0.16, label="EPIC Head Sink Window (16 tok)"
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

    # Panel (b): GDN Auxiliary Memory vs First-Token KL Divergence
    order = [
        ("dense_256", "Dense-bf16\n(p=256)", "#7f7f7f"),
        ("lowrank16_int8_256", "LowRank16-int8\n(p=256)", "#2ca02c"),
        ("lowrank16_int8_512", "LowRank16-int8\n(p=512)", "#1f77b4"),
        ("scalar_int8_512", "Scalar-int8\n(p=512)", "#ff7f0e"),
    ]
    labels = [o[1] for o in order]
    mems = [modes[o[0]]["gdn_mb_per_1k_tok"] for o in order]
    kls = [modes[o[0]]["mean_first_tok_kl"] for o in order]
    cols = [o[2] for o in order]

    xpos = np.arange(len(order))
    bars = ax2.bar(
        xpos - 0.18,
        mems,
        width=0.35,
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
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max(mems) * 1.22)
    for b_rect, mv in zip(bars, mems):
        ax2.text(
            b_rect.get_x() + b_rect.get_width() / 2,
            mv + 5,
            f"{mv:.0f} MB",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(
        xpos + 0.18,
        kls,
        color="#d62728",
        marker="D",
        markersize=5.8,
        linewidth=1.8,
        label="First-Token KL vs. Full Prefill",
    )
    ax2_r.set_ylabel("Mean First-Token KL Divergence", color="#d62728")
    ax2_r.tick_params(axis="y", colors="#d62728")
    ax2_r.set_ylim(0, max(kls) * 1.32)
    ax2.set_title("(b) Operator Compression vs. Logit Fidelity")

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

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.0))

    # Panel (a): Pure-Transformer (Qwen3-4B) vs Hybrid (Qwen3.5-4B & 9B) Normalized F1 Recovery on 2WikiMQA (N=50)
    p_arms = runs[("Qwen3-4B-4bit", "2wikimqa")]["arms"]
    h4_arms = runs[("Qwen3.5-4B-4bit", "2wikimqa")]["arms"]
    h9_arms = runs[("Qwen3.5-9B-4bit", "2wikimqa")]["arms"]

    comp_methods = [
        ("Zero\n(0%)", "Zero-Refresh", "Zero-Refresh"),
        ("EPIC\n(16+16)", "EPIC-Boundary (16+16)", "EPIC-Boundary (16+16)"),
        ("CacheBlend\n(15%)", "CacheBlend (15%)", "CacheBlend-GDN (15%)"),
        (
            "QuerySelect\n/ Ours (15%)",
            "QuerySelect (15%)",
            "Ours (LowRank-int8, p=256, 15%)",
        ),
    ]
    xp = np.arange(len(comp_methods))
    wp = 0.26
    for idx_m, (m_lbl, arm_dict, is_pure, col) in enumerate(
        [
            ("Qwen3-4B (Pure Transformer)", p_arms, True, "#1f77b4"),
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
                fontsize=6.9,
            )

    ax1.axhline(100.0, color="#333333", linestyle="--", linewidth=1.0)
    ax1.set_xticks(xp)
    ax1.set_xticklabels([c[0] for c in comp_methods])
    ax1.set_ylabel("Normalized F1 Recovery (% of Full Prefill)")
    ax1.set_title("(a) Transformer vs. Hybrid Recovery (2WikiMQA)")
    ax1.set_ylim(0, 118)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.4)

    # Panel (b): Qwen3.5-9B LongBench QA F1 with 95% Bootstrap CIs (2WikiMQA N=50 & MuSiQue N=30)
    arm_keys = [
        ("Zero-Refresh", "Zero\n(0%)"),
        ("EPIC-Boundary (16+16)", "EPIC\n(16+16)"),
        ("CacheBlend-GDN (15%)", "CB+GDN\n(15%)"),
        ("QuerySelect-NoGDN (15%)", "QS-NoGDN\n(15%)"),
        ("Ours (LowRank-int8, p=256, 15%)", "Ours\n(15%)"),
        ("Full-Prefill", "Full\nPrefill"),
    ]
    xb = np.arange(len(arm_keys))
    wb = 0.36
    for s_idx, (ds_k, s_lbl, col) in enumerate(
        [
            (("Qwen3.5-9B-4bit", "2wikimqa"), "2WikiMQA (6.2k tok, N=50)", "#f58518"),
            (("Qwen3.5-9B-4bit", "musique"), "MuSiQue (15.9k tok, N=30)", "#e45756"),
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
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "alpha": 0.75},
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in arm_keys])
    ax2.set_ylabel("QA Token F1 (%, 95% Bootstrap CI)")
    ax2.set_title("(b) Qwen3.5-9B Multi-Hop QA (95% CIs)")
    ax2.set_ylim(0, 86)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.5)

    # Panel (c): Matched-Subset Refresh Budget & Page-Stride Sweep (Qwen3.5-9B, N=25)
    sweep = runs[("Qwen3.5-9B-4bit", "2wikimqa")]["pareto_sweep"]
    for p_sz, col, mk in [(256, "#2ca02c", "o"), (512, "#1f77b4", "s")]:
        pts = [s for s in sweep if s["page_size"] == p_sz]
        pts.sort(key=lambda z: z["target_refresh_ratio"])
        tx = [p["ttft_mean_ms"] for p in pts]
        fy = [p["f1_mean"] for p in pts]
        ax3.plot(
            tx,
            fy,
            color=col,
            marker=mk,
            markersize=5.6,
            linewidth=1.9,
            label=f"Page size p={p_sz} (r=0..35%)",
        )
        for p in pts:
            r_pct = round(100 * p["target_refresh_ratio"])
            sp_f = p["speedup_vs_full"]
            if r_pct in (0, 15, 35):
                yo = 6 if p_sz == 256 else -12
                ax3.annotate(
                    f"r={r_pct}% ({sp_f:.1f}x)",
                    (p["ttft_mean_ms"], p["f1_mean"]),
                    textcoords="offset points",
                    xytext=(-10 if r_pct == 35 else 4, yo),
                    fontsize=7.3,
                    color=col,
                    fontweight="bold" if r_pct == 35 and p_sz == 256 else "normal",
                )

    ax3.set_xlabel("Mean Warm TTFT (ms, N=25 matched sweep)")
    ax3.set_ylabel("2WikiMultihopQA F1 (%)")
    ax3.set_title("(c) Refresh Ratio & Page-Size Sweep (9B)")
    ax3.set_xlim(150, 2550)
    ax3.set_ylim(22, 60)
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.5)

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
