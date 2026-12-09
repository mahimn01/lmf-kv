"""Experiment 1: Controlled Pure-Transformer (Qwen3-4B) vs 3:1 Hybrid (Qwen3.5-4B/9B) KV Drift
and GatedDeltaNet Propagator Compression Study on LongBench Multi-Passage Contexts.
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm import load

from lmf_kv import (
    InMemoryAcl,
    LmfKvHybridEngine,
    PrefixBaselineEngine,
    measure_spatial_and_layerwise_kv_drift,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Identical LongBench extractive QA prompt framing as Experiment 2 (zero setup mismatch)
SYS_PROMPT = (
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


def split_longbench_passages(context: str) -> list[str]:
    raw_parts = re.split(r"Passage\s+\d+:\s*\n?", context)
    out: list[str] = []
    for p in raw_parts:
        ps = p.strip()
        if ps:
            out.append(f"[Passage]\n{ps}\n\n")
    return out


def load_longbench_examples(
    dataset_name: str, limit: int, seed: int = 42
) -> list[dict[str, Any]]:
    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--THUDM--LongBench/snapshots/*/data.zip"
    )
    matches = sorted(glob.glob(pattern))
    if not matches:
        from huggingface_hub import hf_hub_download

        zp = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    else:
        zp = matches[-1]

    with zipfile.ZipFile(zp) as zf:
        raw_lines = (
            zf.read(f"data/{dataset_name}.jsonl").decode("utf-8").strip().splitlines()
        )
    rows = [json.loads(line) for line in raw_lines]
    filtered = []
    for r in rows:
        ps = split_longbench_passages(r["context"])
        if len(ps) >= 6:
            filtered.append({**r, "passages": ps})

    rng = np.random.default_rng(seed)
    idxs = rng.permutation(len(filtered))[:limit]
    return [filtered[int(i)] for i in idxs]


def kl_from_logits(ref_logits: mx.array, approx_logits: mx.array) -> float:
    p_log = ref_logits[0, -1].astype(mx.float32)
    q_log = approx_logits[0, -1].astype(mx.float32)
    p_log = p_log - mx.logsumexp(p_log, keepdims=True)
    q_log = q_log - mx.logsumexp(q_log, keepdims=True)
    p = mx.exp(p_log)
    kl = mx.sum(p * (p_log - q_log))
    mx.eval(kl)
    return max(0.0, float(kl.item()))


def run_drift_across_models(examples: list[dict[str, Any]]) -> dict[str, Any]:
    models = [
        ("Qwen3-4B-4bit", "mlx-community/Qwen3-4B-4bit", "pure_transformer"),
        ("Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-4B-4bit", "hybrid_3to1_gdn"),
        ("Qwen3.5-9B-4bit", "mlx-community/Qwen3.5-9B-4bit", "hybrid_3to1_gdn"),
    ]
    out: dict[str, Any] = {}
    rng = np.random.default_rng(101)

    for label, repo_id, arch_kind in models:
        print(f"\n[Drift Study] Loading {repo_id} ({arch_kind})...", flush=True)
        model, tok = load(repo_id)
        acl = InMemoryAcl()
        acl.add_user("u0", {"g0"})
        eng = LmfKvHybridEngine(
            model,
            tok,
            acl,
            system_prefix=SYS_PROMPT,
            page_size=256,
            gdn_storage="lowrank_int8" if "Qwen3.5" in label else "dense",
            enable_tier2=False,
        )

        layer_acc: dict[int, dict[str, list[float]]] = {}
        spatial_acc: dict[int, list[list[float]]] = {}
        bin_centers: list[int] = []

        for ex_i, ex in enumerate(examples):
            passages = ex["passages"][:8]
            perm = rng.permutation(len(passages))
            doc_ids = []
            for p_i in perm:
                did = f"ex{ex_i}_p{int(p_i)}"
                acl.set_doc_acl(did, {"g0"})
                eng.put_document(did, passages[int(p_i)])
                doc_ids.append(did)

            res = measure_spatial_and_layerwise_kv_drift(
                eng, doc_ids, "u0", max_spatial_tokens=384, spatial_bin_size=16
            )
            bin_centers = res["spatial_bin_centers"]
            for row in res["layerwise"]:
                lid = int(row["layer_idx"])
                slot = layer_acc.setdefault(
                    lid, {"depth": [float(row["depth_frac"])], "k": [], "v": []}
                )
                slot["k"].append(float(row["key_rel_l2_drift"]))
                slot["v"].append(float(row["val_rel_l2_drift"]))

            for lid, curve in res["spatial_key_drift_by_layer"].items():
                spatial_acc.setdefault(int(lid), []).append(curve)

            # Clear cached artifacts per example to keep peak memory small
            eng._tier1.clear()
            eng._docs.clear()
            mx.clear_cache()

        layer_summary = []
        for lid in sorted(layer_acc):
            ks = np.array(layer_acc[lid]["k"])
            vs = np.array(layer_acc[lid]["v"])
            layer_summary.append(
                {
                    "layer_idx": lid,
                    "depth_frac": round(float(layer_acc[lid]["depth"][0]), 4),
                    "key_rel_l2_mean": round(float(ks.mean()), 4),
                    "key_rel_l2_sd": round(float(ks.std(ddof=1)), 4),
                    "val_rel_l2_mean": round(float(vs.mean()), 4),
                    "val_rel_l2_sd": round(float(vs.std(ddof=1)), 4),
                }
            )

        spatial_summary = {}
        for lid in sorted(spatial_acc):
            arr = np.array(spatial_acc[lid], dtype=np.float64)
            spatial_summary[str(lid)] = [round(float(x), 4) for x in arr.mean(axis=0)]

        deep_rows = [r for r in layer_summary if r["depth_frac"] >= 0.5]
        deep_mean = round(float(np.mean([r["key_rel_l2_mean"] for r in deep_rows])), 4)
        out[label] = {
            "repo_id": repo_id,
            "arch_kind": arch_kind,
            "num_total_layers": len(eng.text_model.layers),
            "num_attn_layers": len(eng.attn_indices),
            "num_linear_layers": len(eng.linear_indices),
            "n_examples": len(examples),
            "deep_half_key_rel_l2_mean": deep_mean,
            "final_layer_key_rel_l2_mean": layer_summary[-1]["key_rel_l2_mean"],
            "peak_key_rel_l2_mean": max(r["key_rel_l2_mean"] for r in layer_summary),
            "layerwise": layer_summary,
            "spatial_bin_centers": bin_centers,
            "spatial_key_drift_by_layer": spatial_summary,
        }
        print(
            f"  {label}: first/last attn key drift = "
            f"{layer_summary[0]['key_rel_l2_mean']:.3f} -> {layer_summary[-1]['key_rel_l2_mean']:.3f} "
            f"(deep-half mean={deep_mean:.3f}, peak={max(r['key_rel_l2_mean'] for r in layer_summary):.3f})",
            flush=True,
        )
        del eng, model, tok
        mx.clear_cache()

    return out


def run_gdn_compression_study(examples: list[dict[str, Any]]) -> dict[str, Any]:
    print(
        "\n[GDN Compression Study] Evaluating Qwen3.5-4B-4bit operator spectrum & storage modes...",
        flush=True,
    )
    model, tok = load("mlx-community/Qwen3.5-4B-4bit")

    # 1. Measure 768-head Frobenius RMS spectrum across strides 256 and 512 on a multi-passage corpus
    acl_sp = InMemoryAcl()
    acl_sp.add_user("u0", {"g0"})
    acl_sp.set_doc_acl("corpus_doc", {"g0"})
    long_text = "".join(examples[0]["passages"][:8])

    spectrum_report: dict[str, Any] = {}
    for stride in (256, 512):
        eng_sp = LmfKvHybridEngine(
            model,
            tok,
            acl_sp,
            system_prefix=SYS_PROMPT,
            page_size=stride,
            gdn_storage="dense",
            enable_tier2=False,
        )
        eng_sp.put_document("corpus_doc", long_text)
        cap = eng_sp.prewarm_document("u0", "corpus_doc")
        art = eng_sp._tier1[cap]
        full_pages = [p for p in art.pages if p.num_tokens == stride]
        rms_all = []
        layer_active_frac = np.zeros(len(eng_sp.linear_indices), dtype=np.float64)
        for p in full_pages:
            assert p.gdn_P is not None
            p_np = np.array(p.gdn_P.astype(mx.float32))[:, 0]  # [24, 32, 128, 128]
            rms = np.linalg.norm(p_np, axis=(-2, -1)) / np.sqrt(128.0)  # [24, 32]
            rms_all.append(rms)
            layer_active_frac += (rms >= 0.01).mean(axis=1)
        rms_stack = np.stack(rms_all, axis=0)  # [N_p, 24, 32]
        layer_active_frac /= max(len(full_pages), 1)
        spectrum_report[f"stride_{stride}"] = {
            "num_full_pages": len(full_pages),
            "active_frac_gt_1e-3": round(float((rms_stack >= 1e-3).mean()), 4),
            "active_frac_gt_1e-2": round(float((rms_stack >= 1e-2).mean()), 4),
            "active_frac_gt_5e-2": round(float((rms_stack >= 5e-2).mean()), 4),
            "pruned_frac_lt_1e-2": round(float((rms_stack < 1e-2).mean()), 4),
            "per_linear_layer_active_frac_1e-2": [
                round(float(x), 4) for x in layer_active_frac
            ],
        }
        del eng_sp
        mx.clear_cache()

    # 2. Compare storage footprint (MB/1k tokens, GDN/KV byte ratio), first-token KL, and link TTFT
    configs = [
        ("dense_256", 256, "dense", "full"),
        ("lowrank16_int8_256", 256, "lowrank_int8", "full"),
        ("scalar_int8_256", 256, "scalar_int8", "full"),
        ("lowrank16_int8_512", 512, "lowrank_int8", "full"),
        ("scalar_int8_512", 512, "scalar_int8", "full"),
        ("no_gdn_prop_256", 256, "scalar_int8", "no_gdn_prop"),
    ]

    acl_base = InMemoryAcl()
    acl_base.add_user("u0", {"g0"})
    full_base = PrefixBaselineEngine(
        model,
        tok,
        acl_base,
        system_prefix=SYS_PROMPT,
        per_principal_salt=True,
        max_entries=0,
        store_new_prefixes=False,
    )

    ref_logits_list: list[mx.array] = []
    dense_logits_list: list[mx.array] = []
    eval_queries: list[tuple[list[str], list[str], str]] = []
    rng = np.random.default_rng(202)

    for q_i, ex in enumerate(examples[:20]):
        ps = ex["passages"][:10]
        perm = rng.permutation(len(ps))
        dids = []
        p_texts = []
        for idx_p in perm:
            did = f"q{q_i}_p{int(idx_p)}"
            txt = ps[int(idx_p)]
            acl_base.set_doc_acl(did, {"g0"})
            full_base.put_document(did, txt)
            dids.append(did)
            p_texts.append(txt)
        q_suf = format_query_suffix(ex["input"])
        out_ref = full_base.query("u0", dids, q_suf, max_tokens=1, return_logits=True)
        assert out_ref.final_logits is not None
        ref_logits_list.append(out_ref.final_logits)
        eval_queries.append((dids, p_texts, q_suf))
        full_base._docs.clear()

    storage_comparison = []
    for cfg_name, p_sz, g_mode, l_mode in configs:
        acl_c = InMemoryAcl()
        acl_c.add_user("u0", {"g0"})
        eng_c = LmfKvHybridEngine(
            model,
            tok,
            acl_c,
            system_prefix=SYS_PROMPT,
            page_size=p_sz,
            refresh_ratio=0.15,
            gdn_storage=g_mode,  # type: ignore[arg-type]
            lowrank_r=16,
            active_threshold=0.01,
            enable_tier2=False,
        )
        # Warmup once
        acl_c.set_doc_acl("w0", {"g0"})
        eng_c.put_document("w0", "[Passage]\nWarmup.\n\n")
        _ = eng_c.query("u0", ["w0"], format_query_suffix("Warmup?"), max_tokens=1)
        eng_c._tier1.clear()
        eng_c._docs.clear()

        kls = []
        kls_vs_dense = []
        ttfts = []
        kv_bytes_total = 0
        gdn_bytes_total = 0
        tok_total = 0

        for q_idx_c, ((dids, p_texts, q_suf), ref_l) in enumerate(
            zip(eval_queries, ref_logits_list)
        ):
            for did, txt in zip(dids, p_texts):
                acl_c.set_doc_acl(did, {"g0"})
                eng_c.put_document(did, txt)
                eng_c.prewarm_document("u0", did)
            kv_bytes_total += eng_c.tier1_kv_nbytes
            gdn_bytes_total += eng_c.tier1_gdn_nbytes
            out_c = eng_c.query(
                "u0",
                dids,
                q_suf,
                mode=l_mode,  # type: ignore[arg-type]
                max_tokens=1,
                return_logits=True,
            )
            assert out_c.final_logits is not None
            if cfg_name == "dense_256":
                dense_logits_list.append(out_c.final_logits)
            tok_total += out_c.doc_tokens_total
            kls.append(kl_from_logits(ref_l, out_c.final_logits))
            if q_idx_c < len(dense_logits_list):
                kls_vs_dense.append(
                    kl_from_logits(dense_logits_list[q_idx_c], out_c.final_logits)
                )
            ttfts.append(out_c.ttft_ms)
            eng_c._tier1.clear()
            eng_c._docs.clear()
            mx.clear_cache()

        kv_mb_per_1k = (kv_bytes_total / (1024.0**2)) / (tok_total / 1000.0)
        gdn_mb_per_1k = (gdn_bytes_total / (1024.0**2)) / (tok_total / 1000.0)
        row_res = {
            "config": cfg_name,
            "page_size": p_sz,
            "gdn_storage": g_mode,
            "link_mode": l_mode,
            "kv_mb_per_1k_tok": round(kv_mb_per_1k, 2),
            "gdn_mb_per_1k_tok": round(gdn_mb_per_1k, 2),
            "total_mb_per_1k_tok": round(kv_mb_per_1k + gdn_mb_per_1k, 2),
            "gdn_to_kv_ratio": round(gdn_bytes_total / max(kv_bytes_total, 1), 3),
            "mean_first_tok_kl": round(float(np.mean(kls)), 5),
            "median_first_tok_kl": round(float(np.median(kls)), 5),
            "mean_kl_vs_dense_256": round(float(np.mean(kls_vs_dense)), 5)
            if kls_vs_dense
            else 0.0,
            "median_kl_vs_dense_256": round(float(np.median(kls_vs_dense)), 5)
            if kls_vs_dense
            else 0.0,
            "mean_warm_ttft_ms": round(float(np.mean(ttfts)), 1),
        }
        storage_comparison.append(row_res)
        print(
            f"  {cfg_name:22s}: GDN/KV={row_res['gdn_to_kv_ratio']:.2f}x "
            f"({row_res['gdn_mb_per_1k_tok']:.1f} vs {row_res['kv_mb_per_1k_tok']:.1f} MB/1k tok), "
            f"KL_full={row_res['mean_first_tok_kl']:.4f} (med={row_res['median_first_tok_kl']:.4f}), "
            f"KL_dense={row_res['mean_kl_vs_dense_256']:.4f}, TTFT={row_res['mean_warm_ttft_ms']:.1f} ms",
            flush=True,
        )
        del eng_c
        mx.clear_cache()

    del model, tok
    mx.clear_cache()
    return {
        "head_decay_spectrum": spectrum_report,
        "storage_modes": storage_comparison,
    }


def main() -> None:
    t0 = time.time()
    examples = load_longbench_examples("2wikimqa", limit=20, seed=2026)
    drift_res = run_drift_across_models(examples[:16])
    comp_res = run_gdn_compression_study(examples)

    payload = {
        "dataset_source": "THUDM/LongBench (2wikimqa multi-passage contexts)",
        "elapsed_sec": round(time.time() - t0, 1),
        "controlled_drift": drift_res,
        "gdn_compression": comp_res,
    }
    out_path = RESULTS_DIR / "exp1_drift_and_compression.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
