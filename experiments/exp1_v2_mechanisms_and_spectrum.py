"""[ARCHIVAL — legacy 4-bit MLX path; superseded by modal_lmf_kv_v2.py for paper bfloat16 results.]

Experiment 1 v2 (PREREG_V2_HYBRID_PIC):
  1. Real-weights exactness ladder (Gate #1) on Qwen3.5-4B-4bit & Qwen3.5-9B-4bit;
  2. 200-passage head-decay & singular-value spectrum (per-page 256 & per-passage tail w=8) on BOTH 4B & 9B;
  3. Strictly fixed-selection compression KL + rank sweep (r in {4, 8, 16, 32}) + exact state vs. operator byte accounting;
  4. Within-model causal attribution (Causal-ResetGDN-Only vs. Causal-BlockAttn-Only) on HotpotQA, 2WikiMQA, MuSiQue.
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
from lmf_kv.hybrid_ops import CompressedGdnPage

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


def run_exactness_ladder(
    model: Any, tok: Any, model_label: str, items: list[dict[str, Any]], n_ctx: int = 10
) -> list[dict[str, Any]]:
    print(f"\n=== [{model_label}] Gate #1 Real-Weights Exactness Ladder (N={n_ctx}) ===", flush=True)
    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})
    eng_full = PrefixBaselineEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, per_principal_salt=True, max_entries=0, store_new_prefixes=False
    )
    eng_dense = LmfKvHybridEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=1.0,
        boundary_tokens=8, passage_tail_seam=8, gdn_storage="dense", operator_dtype=mx.float32, enable_tier2=False
    )
    rows = []
    for q_idx, ex in enumerate(items[:n_ctx]):
        ps = ex["permuted_passages"]
        dids = [f"ex_q{q_idx}_p{i}" for i in range(len(ps))]
        q_suf = format_query_suffix(ex["question"])
        for did, txt in zip(dids, ps):
            acl.set_doc_acl(did, {"g0"})
            eng_full.put_document(did, txt)
            eng_dense.put_document(did, txt)

        # 1A: Single unrelocated passage d_0
        o_f0 = eng_full.query("u0", [dids[0]], q_suf, max_tokens=8, return_logits=True)
        o_c0 = eng_dense.query("u0", [dids[0]], q_suf, mode="full", max_tokens=8, return_logits=True)
        kl_1a, _, _ = kl_and_jsd_from_logits(o_f0.final_logits, o_c0.final_logits)

        # 1B: Layer-0 dense tail affine transport after w=8 seam on d_0 -> d_1
        art0 = eng_dense._tier1[eng_dense.prewarm_document("u0", dids[0])]
        art1 = eng_dense._tier1[eng_dense.prewarm_document("u0", dids[1])]
        from lmf_kv.engine import _clone_cache_shallow
        c_seq = _clone_cache_shallow(eng_dense._sys_cache, total_alloc=len(eng_dense.sys_tokens) + art0.num_tokens + art1.num_tokens + 8)
        eng_dense._run_model_chunked(list(art0.tokens) + list(art1.tokens), c_seq)
        s_true_l0 = c_seq[eng_dense.linear_indices[0]][1].astype(mx.float32)

        c_seam = _clone_cache_shallow(eng_dense._sys_cache, total_alloc=len(eng_dense.sys_tokens) + art0.num_tokens + 16)
        eng_dense._run_model_chunked(list(art0.tokens) + list(art1.tokens[:8]), c_seam)
        s_live_w_l0 = c_seam[eng_dense.linear_indices[0]][1].astype(mx.float32)
        assert art1.passage_tail_P is not None and art1.passage_tail_U is not None
        s_pred_l0 = (s_live_w_l0 @ art1.passage_tail_P[0].astype(mx.float32)) + art1.passage_tail_U[0].astype(mx.float32)
        mx.eval(s_true_l0, s_pred_l0)
        l0_rel_err = float((mx.linalg.norm(s_true_l0 - s_pred_l0) / mx.maximum(mx.linalg.norm(s_true_l0), 1e-8)).item())

        # 1C: Full multi-passage refresh_ratio=1.0 == Full-Prefill
        o_full = eng_full.query("u0", dids, q_suf, max_tokens=16, return_logits=True)
        eng_dense.refresh_ratio = 1.0
        o_r1 = eng_dense.query("u0", dids, q_suf, mode="full", max_tokens=16, return_logits=True)
        kl_1c, _, _ = kl_and_jsd_from_logits(o_full.final_logits, o_r1.final_logits)

        row = {
            "q_idx": q_idx,
            "n_passages": len(ps),
            "single_doc_kl": round(kl_1a, 6),
            "single_doc_ans_match": o_f0.answer_text == o_c0.answer_text,
            "layer0_tail_seam8_rel_l2": round(l0_rel_err, 6),
            "refresh1_kl": round(kl_1c, 6),
            "refresh1_ans_match": o_full.answer_text == o_r1.answer_text,
        }
        rows.append(row)
        eng_full._docs.clear()
        eng_dense._docs.clear()
        eng_dense._tier1.clear()
        mx.clear_cache()

    print(
        f"  Exactness summary ({model_label}): single_doc_match={sum(r['single_doc_ans_match'] for r in rows)}/{len(rows)} "
        f"(max KL={max(r['single_doc_kl'] for r in rows):.5f}), "
        f"refresh1_match={sum(r['refresh1_ans_match'] for r in rows)}/{len(rows)} "
        f"(max KL={max(r['refresh1_kl'] for r in rows):.5f}), "
        f"max Layer-0 seam-8 rel L2={max(r['layer0_tail_seam8_rel_l2'] for r in rows):.6f}",
        flush=True,
    )
    return rows


def run_spectrum_and_rank_study(
    model: Any, tok: Any, model_label: str, passages_pool: list[str], n_passages: int = 200
) -> dict[str, Any]:
    """Measure head-decay Frobenius spectrum and singular-value energy over 200 passages (both page-256 and passage-tail w=8)."""
    print(f"\n=== [{model_label}] 200-Passage Head-Decay & Singular-Value Spectrum ===", flush=True)
    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})
    eng = LmfKvHybridEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, page_size=256,
        boundary_tokens=8, passage_tail_seam=8, gdn_storage="dense", operator_dtype=mx.float32, enable_tier2=False
    )

    n_lin = len(eng.linear_indices)
    page_rms_list = []
    pass_rms_list = []
    sv_energy_page = {r: [] for r in (4, 8, 16, 32)}
    sv_energy_pass = {r: [] for r in (4, 8, 16, 32)}
    trace_rel_reduction_page = []
    trace_rel_reduction_pass = []

    selected = passages_pool[:n_passages]
    for p_i, txt in enumerate(selected):
        did = f"sp_{p_i}"
        acl.set_doc_acl(did, {"g0"})
        eng.put_document(did, txt)
        cap = eng.prewarm_document("u0", did)
        art = eng._tier1[cap]

        # Full 256-token pages
        for pg in art.pages:
            if pg.num_tokens == 256 and pg.gdn_P is not None:
                p_np = np.array(pg.gdn_P.astype(mx.float32))[:, 0]  # [L_lin, H_v, D_k, D_k]
                d_k = p_np.shape[-1]
                rms = np.linalg.norm(p_np, axis=(-2, -1)) / np.sqrt(d_k)
                page_rms_list.append(rms)
                # Compute exact SVD on first 40 passages to keep runtime fast (~10s)
                if p_i < 40:
                    flat = p_np.reshape(-1, d_k, d_k)
                    act = rms.reshape(-1) >= 0.01
                    if np.any(act):
                        p_a = flat[act]
                        gam = np.trace(p_a, axis1=-2, axis2=-1) / float(d_k)
                        delta = p_a - gam[:, None, None] * np.eye(d_k, dtype=np.float32)[None]
                        p_norm2 = np.sum(p_a * p_a, axis=(-2, -1))
                        d_norm2 = np.sum(delta * delta, axis=(-2, -1))
                        trace_rel_reduction_page.append(float(np.mean(1.0 - d_norm2 / np.maximum(p_norm2, 1e-12))))
                        sv = np.linalg.svd(delta, compute_uv=False)
                        s2 = sv * sv
                        tot2 = np.maximum(np.sum(s2, axis=-1), 1e-12)
                        for r in (4, 8, 16, 32):
                            sv_energy_page[r].append(float(np.mean(np.sum(s2[:, :r], axis=-1) / tot2)))

        # Passage-level tail operator (after w=8 seam)
        if art.passage_tail_P is not None and art.num_tokens >= 64:
            pt_np = np.array(art.passage_tail_P.astype(mx.float32))[:, 0]
            d_k = pt_np.shape[-1]
            rms_t = np.linalg.norm(pt_np, axis=(-2, -1)) / np.sqrt(d_k)
            pass_rms_list.append(rms_t)
            if p_i < 40:
                flat = pt_np.reshape(-1, d_k, d_k)
                act = rms_t.reshape(-1) >= 0.01
                if np.any(act):
                    p_a = flat[act]
                    gam = np.trace(p_a, axis1=-2, axis2=-1) / float(d_k)
                    delta = p_a - gam[:, None, None] * np.eye(d_k, dtype=np.float32)[None]
                    p_norm2 = np.sum(p_a * p_a, axis=(-2, -1))
                    d_norm2 = np.sum(delta * delta, axis=(-2, -1))
                    trace_rel_reduction_pass.append(float(np.mean(1.0 - d_norm2 / np.maximum(p_norm2, 1e-12))))
                    sv = np.linalg.svd(delta, compute_uv=False)
                    s2 = sv * sv
                    tot2 = np.maximum(np.sum(s2, axis=-1), 1e-12)
                    for r in (4, 8, 16, 32):
                        sv_energy_pass[r].append(float(np.mean(np.sum(s2[:, :r], axis=-1) / tot2)))

        eng._tier1.clear()
        eng._docs.clear()
        if (p_i + 1) % 50 == 0:
            mx.clear_cache()
            print(f"  spectrum progress {p_i+1}/{len(selected)} passages...", flush=True)

    def _summ_rms(rms_list: list[np.ndarray], sv_map: dict[int, list[float]], tr_red: list[float]) -> dict[str, Any]:
        arr = np.stack(rms_list, axis=0)  # [N, L_lin, H_v]
        return {
            "n_samples": int(arr.shape[0]),
            "n_linear_layers": int(arr.shape[1]),
            "n_v_heads": int(arr.shape[2]),
            "active_frac_ge_1e-3": round(float((arr >= 1e-3).mean()), 4),
            "active_frac_ge_1e-2": round(float((arr >= 1e-2).mean()), 4),
            "active_frac_ge_5e-2": round(float((arr >= 5e-2).mean()), 4),
            "pruned_frac_lt_1e-2": round(float((arr < 1e-2).mean()), 4),
            "per_layer_active_frac_ge_1e-2": [round(float(x), 4) for x in (arr >= 1e-2).mean(axis=(0, 2))],
            "trace_shift_energy_reduction_mean": round(float(np.mean(tr_red)), 4) if tr_red else 0.0,
            "delta_svd_energy_captured_by_rank": {str(r): round(float(np.mean(v)), 4) if v else 0.0 for r, v in sv_map.items()},
        }

    out = {
        "page_256": _summ_rms(page_rms_list, sv_energy_page, trace_rel_reduction_page),
        "passage_tail_w8": _summ_rms(pass_rms_list, sv_energy_pass, trace_rel_reduction_pass),
    }
    print(f"  [{model_label}] page_256 pruned(<1e-2)={out['page_256']['pruned_frac_lt_1e-2']*100:.1f}%, svd_energy={out['page_256']['delta_svd_energy_captured_by_rank']}", flush=True)
    print(f"  [{model_label}] passage_tail_w8 pruned(<1e-2)={out['passage_tail_w8']['pruned_frac_lt_1e-2']*100:.1f}%, svd_energy={out['passage_tail_w8']['delta_svd_energy_captured_by_rank']}", flush=True)
    return out


def run_fixed_selection_compression_study(
    model: Any, tok: Any, model_label: str, items: list[dict[str, Any]], n_queries: int = 40
) -> list[dict[str, Any]]:
    """Legacy MLX archival script: compare separated state vs operator bytes and KL under fixed page selection."""
    print(f"\n=== [{model_label}] Fixed-Selection Compression & Rank Sweep (N={n_queries}) ===", flush=True)
    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})

    eng_full = PrefixBaselineEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, per_principal_salt=True, max_entries=0, store_new_prefixes=False
    )
    eng_ref = LmfKvHybridEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
        boundary_tokens=8, passage_tail_seam=8, gdn_storage="dense", operator_dtype=mx.float32, enable_tier2=False
    )

    ref_full_logits = []
    ref_dense_page_logits = []
    ref_hypic_dense_logits = []
    fixed_page_masks: list[set[tuple[int, int]]] = []
    eval_pack = []

    for q_i, ex in enumerate(items[:n_queries]):
        ps = ex["permuted_passages"]
        dids = [f"fc_q{q_i}_p{i}" for i in range(len(ps))]
        q_suf = format_query_suffix(ex["question"])
        for did, txt in zip(dids, ps):
            acl.set_doc_acl(did, {"g0"})
            eng_full.put_document(did, txt)
            eng_ref.put_document(did, txt)
            eng_ref.prewarm_document("u0", did)
        o_full = eng_full.query("u0", dids, q_suf, max_tokens=1, return_logits=True)
        o_dp = eng_ref.query("u0", dids, q_suf, mode="full", max_tokens=1, return_logits=True)
        o_hd = eng_ref.query("u0", dids, q_suf, mode="hypic_dense", max_tokens=1, return_logits=True)
        # Reconstruct exact selected_set from selected_pages
        did_to_idx = {did: i for i, did in enumerate(dids)}
        sel_set = {(did_to_idx[d], p) for d, p, _ in o_dp.selected_pages}
        ref_full_logits.append(o_full.final_logits)
        ref_dense_page_logits.append(o_dp.final_logits)
        ref_hypic_dense_logits.append(o_hd.final_logits)
        fixed_page_masks.append(sel_set)
        eval_pack.append((dids, ps, q_suf))
        eng_full._docs.clear()
        eng_ref._docs.clear()
        eng_ref._tier1.clear()
        mx.clear_cache()

    configs = [
        # (name, granularity, gdn_storage, lowrank_r, link_mode, use_fixed_mask)
        ("page256_dense_bf16", "page", "dense", 16, "full", True),
        ("page256_lowrank4_int8", "page", "lowrank_int8", 4, "full", True),
        ("page256_lowrank8_int8", "page", "lowrank_int8", 8, "full", True),
        ("page256_lowrank16_int8", "page", "lowrank_int8", 16, "full", True),
        ("page256_lowrank32_int8", "page", "lowrank_int8", 32, "full", True),
        ("page256_scalar_int8", "page", "scalar_int8", 16, "full", True),
        ("page256_nogdn_prop", "page", "scalar_int8", 16, "no_gdn_prop", True),
        ("passage_hypic_dense_w8", "passage", "dense", 16, "hypic_dense", False),
        ("passage_hypic_lr8_w8", "passage", "lowrank_int8", 8, "hypic_lowrank", False),
        ("passage_hypic_lr16_w8", "passage", "lowrank_int8", 16, "hypic_lowrank", False),
        ("passage_hypic_lr32_w8", "passage", "lowrank_int8", 32, "hypic_lowrank", False),
        ("passage_linearkv_w8", "passage", "lowrank_int8", 16, "linearkv_seam", False),
    ]

    out_rows = []
    for cname, gran, g_st, rank_r, lmode, use_fix in configs:
        eng_c = LmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
            boundary_tokens=8, passage_tail_seam=8 if gran == "passage" else None,
            gdn_storage=g_st, lowrank_r=rank_r, active_threshold=0.01,
            operator_dtype=mx.bfloat16, enable_tier2=False
        )
        kl_full_list, kl_ref_list = [], []
        kv_b = st_b = op_b = tot_toks = 0

        for q_i, (dids, ps, q_suf) in enumerate(eval_pack):
            for did, txt in zip(dids, ps):
                eng_c.put_document(did, txt)
                eng_c.prewarm_document("u0", did)
            kv_b += eng_c.tier1_kv_nbytes
            if gran == "page":
                st_b += eng_c.tier1_gdn_state_nbytes
                op_b += eng_c.tier1_gdn_operator_nbytes if lmode != "no_gdn_prop" else 0
            else:
                if lmode == "hypic_dense":
                    st_b += eng_c.tier1_hypic_dense_state_nbytes
                    op_b += eng_c.tier1_hypic_dense_operator_nbytes
                elif lmode == "hypic_lowrank":
                    st_b += eng_c.tier1_hypic_compressed_state_nbytes
                    op_b += eng_c.tier1_hypic_compressed_operator_nbytes
                else:
                    st_b += eng_c.tier1_linearkv_nbytes
                    op_b += 0

            out_c = eng_c.query(
                "u0", dids, q_suf, mode=lmode, max_tokens=1, return_logits=True,
                fixed_selected_pages=fixed_page_masks[q_i] if use_fix else None,
            )
            tot_toks += out_c.doc_tokens_total
            kl_f, _, _ = kl_and_jsd_from_logits(ref_full_logits[q_i], out_c.final_logits)
            ref_base = ref_dense_page_logits[q_i] if gran == "page" else ref_hypic_dense_logits[q_i]
            kl_d, _, _ = kl_and_jsd_from_logits(ref_base, out_c.final_logits)
            kl_full_list.append(kl_f)
            kl_ref_list.append(kl_d)
            eng_c._docs.clear()
            eng_c._tier1.clear()
            mx.clear_cache()

        toks_k = max(tot_toks / 1000.0, 1e-6)
        row = {
            "config": cname,
            "granularity": gran,
            "rank": rank_r,
            "kv_mib_per_1k": round((kv_b / (1024.0**2)) / toks_k, 2),
            "gdn_state_mib_per_1k": round((st_b / (1024.0**2)) / toks_k, 2),
            "gdn_operator_mib_per_1k": round((op_b / (1024.0**2)) / toks_k, 2),
            "gdn_total_mib_per_1k": round(((st_b + op_b) / (1024.0**2)) / toks_k, 2),
            "total_cache_mib_per_1k": round(((kv_b + st_b + op_b) / (1024.0**2)) / toks_k, 2),
            "gdn_to_kv_ratio": round((st_b + op_b) / max(kv_b, 1), 3),
            "kl_vs_full_mean": round(float(np.mean(kl_full_list)), 4),
            "kl_vs_full_median": round(float(np.median(kl_full_list)), 4),
            "kl_vs_dense_ref_mean": round(float(np.mean(kl_ref_list)), 5),
            "kl_vs_dense_ref_median": round(float(np.median(kl_ref_list)), 5),
        }
        out_rows.append(row)
        print(
            f"  {cname:24s}: KV={row['kv_mib_per_1k']:5.2f} GDN_st={row['gdn_state_mib_per_1k']:5.2f} "
            f"GDN_op={row['gdn_operator_mib_per_1k']:5.2f} TotGDN={row['gdn_total_mib_per_1k']:5.2f} MiB/1k "
            f"| KL_full={row['kl_vs_full_mean']:.4f} (med {row['kl_vs_full_median']:.4f}) "
            f"| KL_dense={row['kl_vs_dense_ref_mean']:.5f}",
            flush=True,
        )
    return out_rows


def run_causal_split(
    model: Any, tok: Any, model_label: str, dataset_name: str, items: list[dict[str, Any]], n_queries: int = 50
) -> dict[str, Any]:
    """Within-model causal attribution: Full-Prefill vs Causal-ResetGDN-Only vs Causal-BlockAttn-Only."""
    print(f"\n=== [{model_label}] Within-Model Causal Split on {dataset_name} (N={n_queries}) ===", flush=True)
    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})
    eng_full = PrefixBaselineEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, per_principal_salt=True, max_entries=0, store_new_prefixes=False
    )
    eng_m = LmfKvHybridEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, gdn_storage="lowrank_int8", enable_tier2=False
    )
    arms = ("Full-Prefill", "Causal-ResetGDN-Only", "Causal-BlockAttn-Only")
    f1s = {a: [] for a in arms}
    agrees = {a: [] for a in arms}
    kls = {a: [] for a in arms}
    rows = []

    for q_i, ex in enumerate(items[:n_queries]):
        ps = ex["permuted_passages"]
        dids = [f"cs_{dataset_name}_{q_i}_p{i}" for i in range(len(ps))]
        q_suf = format_query_suffix(ex["question"])
        for did, txt in zip(dids, ps):
            acl.set_doc_acl(did, {"g0"})
            eng_full.put_document(did, txt)
            eng_m.put_document(did, txt)
            eng_m.prewarm_document("u0", did)

        o_f = eng_full.query("u0", dids, q_suf, max_tokens=24, return_logits=True)
        o_rg = eng_m.query("u0", dids, q_suf, mode="causal_reset_gdn", max_tokens=24, return_logits=True)
        o_ba = eng_m.query("u0", dids, q_suf, mode="causal_block_attn", max_tokens=24, return_logits=True)

        qrow = {"q_idx": q_i, "id": ex["id"], "answers": ex["answers"], "arms": {}}
        for name, out in (("Full-Prefill", o_f), ("Causal-ResetGDN-Only", o_rg), ("Causal-BlockAttn-Only", o_ba)):
            f1 = qa_f1_max(out.answer_text, ex["answers"])
            ag = qa_f1_single(out.answer_text, o_f.answer_text)
            kl, _, _ = kl_and_jsd_from_logits(o_f.final_logits, out.final_logits)
            f1s[name].append(f1)
            agrees[name].append(ag)
            kls[name].append(kl)
            qrow["arms"][name] = {"ans": out.answer_text, "f1": round(f1, 4), "kl": round(kl, 4)}
        rows.append(qrow)

        eng_full._docs.clear()
        eng_m._docs.clear()
        eng_m._tier1.clear()
        mx.clear_cache()

    summary = {}
    for a in arms:
        fm, flo, fhi = bootstrap_ci_95(f1s[a])
        dm, dlo, dhi = paired_bootstrap_diff_ci(f1s[a], f1s["Full-Prefill"])
        summary[a] = {
            "f1_mean": fm,
            "f1_ci95": [flo, fhi],
            "f1_diff_vs_full": dm,
            "f1_diff_vs_full_ci95": [dlo, dhi],
            "agree_full_f1": round(100.0 * float(np.mean(agrees[a])), 2),
            "kl_mean": round(float(np.mean(kls[a])), 4),
            "kl_median": round(float(np.median(kls[a])), 4),
        }
        print(f"  {a:24s}: F1={fm:5.2f}% [{flo:.1f}, {fhi:.1f}] (diff={dm:+.2f}), Agree={summary[a]['agree_full_f1']:5.2f}%, KL={summary[a]['kl_mean']:.3f}", flush=True)
    return {"dataset": dataset_name, "n": len(rows), "summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-passages", type=int, default=200)
    ap.add_argument("--n-comp", type=int, default=40)
    ap.add_argument("--n-causal", type=int, default=50)
    ap.add_argument("--out", default=str(RESULTS_DIR / "exp1_v2_mechanisms_and_spectrum.json"))
    args = ap.parse_args()

    t0 = time.time()
    twowiki = load_longbench_subset("2wikimqa", 60, max_chars=None, seed=2026)
    hotpot = load_longbench_subset("hotpotqa", 60, max_chars=None, seed=2028)
    musique = load_longbench_subset("musique", 60, max_chars=None, seed=2027)

    # Collect 200+ distinct passages from 2wikimqa + hotpotqa
    passages_pool: list[str] = []
    seen_p = set()
    for ds in (twowiki, hotpot):
        for ex in ds:
            for p in ex["passages"]:
                if p not in seen_p and len(p) >= 200:
                    seen_p.add(p)
                    passages_pool.append(p)

    results: dict[str, Any] = {"models": {}, "elapsed_sec": 0.0}
    out_path = Path(args.out)

    for label, repo_id in (
        ("Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-4B-4bit"),
        ("Qwen3.5-9B-4bit", "mlx-community/Qwen3.5-9B-4bit"),
    ):
        model, tok = load(repo_id)
        m_res: dict[str, Any] = {}
        m_res["exactness_gate1"] = run_exactness_ladder(model, tok, label, twowiki, n_ctx=10)
        m_res["spectrum_200_passages"] = run_spectrum_and_rank_study(
            model, tok, label, passages_pool, n_passages=args.n_passages
        )
        m_res["fixed_selection_compression"] = run_fixed_selection_compression_study(
            model, tok, label, twowiki, n_queries=args.n_comp
        )
        m_res["causal_splits"] = {
            "2wikimqa": run_causal_split(model, tok, label, "2wikimqa", twowiki, n_queries=args.n_causal),
            "hotpotqa": run_causal_split(model, tok, label, "hotpotqa", hotpot, n_queries=args.n_causal),
            "musique": run_causal_split(model, tok, label, "musique", musique, n_queries=args.n_causal),
        }
        results["models"][label] = m_res
        results["elapsed_sec"] = round(time.time() - t0, 1)
        out_path.write_text(json.dumps(results, indent=2))
        del model, tok
        mx.clear_cache()

    print(f"\nSaved {out_path} in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
