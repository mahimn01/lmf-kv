"""Generate publication-grade vector PDF and PNG figures from Experiment 1 & Experiment 2 JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def make_fig1_drift_and_ablations(exp2: dict, fig_dir: Path) -> None:
    models = list(exp2["models"].keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    colors = {
        models[0]: ("#1f77b4", "#6baed6", "Qwen3.5-4B"),
        models[-1]: ("#d95f02", "#fdae6b", "Qwen3.5-9B"),
    }

    for m_id in models:
        c_k, c_v, short = colors[m_id]
        drift = exp2["models"][m_id]["layerwise_kv_drift"]
        layers = [d["layer_idx"] for d in drift]
        k_drift = [100.0 * d["key_rel_l2_drift"] for d in drift]
        v_drift = [100.0 * d["val_rel_l2_drift"] for d in drift]
        ax1.plot(
            layers,
            k_drift,
            marker="o",
            linewidth=2.1,
            color=c_k,
            label=f"{short} Key Drift",
        )
        ax1.plot(
            layers,
            v_drift,
            marker="s",
            linewidth=1.7,
            linestyle=":",
            color=c_v,
            label=f"{short} Value Drift",
        )

    ax1.axhspan(
        0, 25, color="#2ca02c", alpha=0.09, label="Low-Drift Scoring Zone (<25%)"
    )
    ax1.set_xticks([3, 7, 11, 15, 19, 23, 27, 31])
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("Full-Attention Layer Index (3:1 GatedDeltaNet Interleaved)")
    ax1.set_ylabel("Relocated Doc Relative L2 Drift (%)")
    ax1.set_title("(a) Recurrent-Residual KV Drift Across Depth (H3.1)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94)

    arm_order = [
        ("LMF-KV-Zero", "Zero\n(0% ref)"),
        ("LMF-KV-Boundary", "Boundary\n(EPIC 16+16)"),
        ("LMF-KV-NoGDNProp", "NoGDNProp\n(static U)"),
        ("LMF-KV", "LMF-KV\n(Layer-3 m=2)"),
        ("Isolated-Full", "Isolated-Full\n(100% prefill)"),
    ]
    x = np.arange(len(arm_order))
    width = 0.36
    for idx, m_id in enumerate(models):
        short = "Qwen3.5-4B" if "4B" in m_id else "Qwen3.5-9B"
        col = "#1f77b4" if idx == 0 else "#d95f02"
        accs = [
            exp2["models"][m_id]["arms"][a_key]["overall_acc_pct"]
            for a_key, _ in arm_order
        ]
        offset = -width / 2 if idx == 0 else width / 2
        bars = ax2.bar(
            x + offset, accs, width=width, color=col, alpha=0.88, label=short
        )
        for b, val in zip(bars, accs):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.1,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in arm_order])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Multi-Document Accuracy (%, N=96)")
    ax2.set_title("(b) Hybrid Composition Ablation Recovery (H3.2 & H3.3)")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig1_hybrid_kv_drift_and_ablations.{ext}")
    plt.close(fig)


def make_fig2_systems_and_security(exp1: dict, fig_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 3.9))

    # Panel A: Sibling-Fork & Best-of-8 KV RAM (9B)
    row_9b = exp1["part_1a_sibling_fork_and_branching"][-1]
    chat = row_9b["chat_5turn_sibling_fork"]
    bon = row_9b["best_of_8_branching"]

    cats = ["5-Turn <think>\nSibling Forks (14k)", "8-Way Best-of-N\nRollouts (4.1k)"]
    x1 = np.arange(len(cats))
    w = 0.25
    b_unsh = [
        chat["contiguous_lru_with_ancestors_kv_mb"],
        bon["unshared_per_branch_kv_mb"],
    ]
    b_dehy = [
        chat["ancestor_dehydrated_sibling_leaves_kv_mb"],
        bon["unshared_per_branch_kv_mb"],
    ]
    b_cow = [
        chat["lmf_kv_cow_paged_kv_mb"],
        bon["lmf_kv_cow_paged_kv_mb"],
    ]

    ax1.bar(x1 - w, b_unsh, width=w, color="#8c564b", label="Contiguous LRU")
    ax1.bar(x1, b_dehy, width=w, color="#ff7f0e", label="Ancestor-Dehydrated")
    bars_cow = ax1.bar(
        x1 + w, b_cow, width=w, color="#2ca02c", label="LMF-KV COW Pages"
    )
    for b, v in zip(bars_cow, b_cow):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 35,
            f"{v:.0f} MB",
            ha="center",
            fontsize=7.6,
            fontweight="bold",
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Retained Full-Attention KV RAM (MB)")
    ax1.set_title("(a) Paged COW Sibling-Fork Memory (H2)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: 102-PR Co-Access Trace Prefill Compute (Subsystem-Scoped, 414 interactive queries)
    pol_sub = next(
        p
        for p in exp1["part_1c_pr_trace_sharing"]["policies"]
        if p["policy"] == "subsystem_scoped"
    )
    tr = pol_sub["two_turn_interactive_414"]
    methods = [
        "Unshared",
        "KVGov\n(User Salt)",
        "Mono-\nPrefix",
        "LMF-KV\n(Tier-1)",
        "LMF-KV\n(T1+T2)",
    ]
    mtoks = [
        tr["unshared_cold_tokens"] / 1e6,
        tr["kvgov_prefill_tokens"] / 1e6,
        tr["mono_prefix_prefill_tokens"] / 1e6,
        tr["lmf_kv_tier1_only_tokens"] / 1e6,
        tr["lmf_kv_full_tokens"] / 1e6,
    ]
    cols_b = ["#7f7f7f", "#d62728", "#ff7f0e", "#6baed6", "#1f77b4"]
    bars_b = ax2.bar(np.arange(len(methods)), mtoks, color=cols_b, width=0.58)
    for b, v in zip(bars_b, mtoks):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.05,
            f"{v:.2f}M",
            ha="center",
            fontsize=7.7,
        )
    ax2.set_xticks(np.arange(len(methods)))
    ax2.set_xticklabels(methods)
    ax2.set_ylim(0, max(mtoks) * 1.16)
    ax2.set_ylabel("Live Prefilled Document Tokens (Millions)")
    ax2.set_title("(b) 102-PR Co-Access Trace Compute (H1.3)")

    # Panel C: PROMPTPEEK Timing Side-Channel Mutual Information & |t|
    sec = exp1["part_1b_promptpeek_and_revocation"]
    p_names = [
        "LMF-KV\ndoc_id Probe\n(N=1,000)",
        "LMF-KV\nSecret-Text\n(N=1,000)",
        "Unprotected\nGlobal Cache\n(Control)",
    ]
    doc_probe_obj = sec.get(
        "doc_id_stationary_blocks_1000", sec["doc_id_timing_probes_1000"]
    )
    mi_vals = [
        doc_probe_obj["mi_miller_madow_bits"],
        sec["pasted_secret_text_probes_1000"]["mi_miller_madow_bits"],
        sec["unprotected_global_cache_positive_control_100"]["mi_miller_madow_bits"],
    ]
    t_vals = [
        abs(doc_probe_obj["welch_t"]),
        abs(sec["pasted_secret_text_probes_1000"]["welch_t"]),
        abs(sec["unprotected_global_cache_positive_control_100"]["welch_t"]),
    ]
    cols_c = ["#2ca02c", "#2ca02c", "#d62728"]
    bars_c = ax3.bar(np.arange(3), mi_vals, color=cols_c, width=0.52)
    ax3.axhline(
        0.02,
        color="#111111",
        linestyle="--",
        linewidth=1.1,
        label="H1 Threshold (0.02 bits)",
    )
    for b, mv, tv in zip(bars_c, mi_vals, t_vals):
        ax3.text(
            b.get_x() + b.get_width() / 2,
            max(mv, 0.01) + 0.03,
            f"{mv:.4f} b\n(|t|={tv:.2f})",
            ha="center",
            fontsize=7.5,
        )
    ax3.set_xticks(np.arange(3))
    ax3.set_xticklabels(p_names)
    ax3.set_ylim(0, max(1.15, max(mi_vals) * 1.22))
    ax3.set_ylabel("Timing Mutual Information I(TTFT; Hot) [bits]")
    ax3.set_title("(c) PROMPTPEEK Side-Channel Audit (H1.1)")
    ax3.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig2_systems_memory_sharing_security.{ext}")
    plt.close(fig)


def make_fig3_two_regime_pareto(exp2: dict, fig_dir: Path) -> None:
    models = list(exp2["models"].keys())
    target_model = models[-1]  # Qwen3.5-9B-4bit (primary flagship panel)
    short_m = "Qwen3.5-9B-4bit" if "9B" in target_model else target_model
    arms = exp2["models"][target_model]["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1))

    # Left panel: Two-Regime Accuracy Crossover (Regime A Structured vs Regime B Narrative)
    show_arms = ["Isolated-Full", "LMF-KV-Zero", "LMF-KV-Boundary", "LMF-KV", "LMF-CLP"]
    labels = [
        "Isolated-\nFull",
        "LMF-KV-\nZero",
        "LMF-KV-\nBoundary",
        "LMF-KV\n(Ours)",
        "LMF-CLP\n(Symbolic)",
    ]
    spec_acc = [arms[a]["regime_a_spec_acc_pct"] for a in show_arms]
    narr_acc = [arms[a]["regime_b_narrative_acc_pct"] for a in show_arms]

    x = np.arange(len(show_arms))
    w = 0.36
    b1 = ax1.bar(
        x - w / 2,
        spec_acc,
        width=w,
        color="#377eb8",
        label="Regime A: Structured Spec & Abstention",
    )
    b2 = ax1.bar(
        x + w / 2,
        narr_acc,
        width=w,
        color="#e41a1c",
        label="Regime B: Unstructured Incident Narrative",
    )
    for bars in (b1, b2):
        for b in bars:
            ax1.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.0,
                f"{b.get_height():.0f}",
                ha="center",
                fontsize=7.4,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Regime Accuracy (%)")
    ax1.set_title(f"(a) Two-Regime Crossover on {short_m} (H4)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Right panel: Overall Accuracy vs Warm TTFT (ms, log scale) across both models
    markers = {
        "Isolated-Full": ("s", "#7f7f7f"),
        "Mono-Prefix": ("^", "#ff7f0e"),
        "LMF-KV-Zero": ("v", "#d62728"),
        "LMF-KV-Boundary": ("D", "#9467bd"),
        "LMF-KV": ("*", "#2ca02c"),
        "LMF-CLP": ("P", "#1f77b4"),
    }
    for arm_key, (mk, col) in markers.items():
        a_obj = arms[arm_key]
        sz = 170 if arm_key == "LMF-KV" else 95
        ax2.scatter(
            a_obj["mean_ttft_ms"],
            a_obj["overall_acc_pct"],
            marker=mk,
            s=sz,
            color=col,
            edgecolors="#111111",
            linewidths=0.7,
            zorder=4,
            label=f"{arm_key} ({a_obj['mean_ttft_ms']:.0f} ms)",
        )
        # Also plot Tier-2 repeat hit point for LMF-KV
        if arm_key == "LMF-KV":
            ax2.scatter(
                a_obj["repeat_tier2_ttft_ms"],
                a_obj["overall_acc_pct"],
                marker="*",
                s=140,
                color="#006d2c",
                edgecolors="#111111",
                linewidths=0.7,
                zorder=5,
                label=f"LMF-KV Tier-2 Hit ({a_obj['repeat_tier2_ttft_ms']:.0f} ms)",
            )

    ax2.set_xscale("log")
    ax2.set_ylim(25, 106)
    ax2.set_xlabel("Warm Request TTFT [ms, log scale] (lower is faster)")
    ax2.set_ylabel("Overall Multi-Document Accuracy (%)")
    ax2.set_title(f"(b) Accuracy vs. Warm TTFT Frontier ({short_m})")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_two_regime_pareto_clp_vs_kv.{ext}")
    plt.close(fig)


def main() -> None:
    _setup_style()
    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    fig_dir = root.parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    exp1 = json.loads(
        (res_dir / "exp1_systems_security.json").read_text(encoding="utf-8")
    )
    exp2 = json.loads((res_dir / "exp2_hybrid_pareto.json").read_text(encoding="utf-8"))

    make_fig1_drift_and_ablations(exp2, fig_dir)
    make_fig2_systems_and_security(exp1, fig_dir)
    make_fig3_two_regime_pareto(exp2, fig_dir)
    print(f"Generated figures in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
