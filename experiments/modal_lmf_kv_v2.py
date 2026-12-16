"""Modal H100 (bf16) runner for LMF-KV v2 (PREREG_V2_HYBRID_PIC).

Runs all four stages cleanly on a dedicated 80 GB H100 in unquantized bfloat16 using HuggingFace
`transformers>=5.27`, caching weights & results on a persistent Modal Volume (`lmf-kv-v2-vol`):
  - `--stage gate1`: Real-weights exactness verification (~2-3 min, ~$0.18) on Qwen3.5-4B & Qwen3-4B.
  - `--stage exp1`:  Gate #1 (N=10), 200-passage spectrum, fixed-selection compression/rank sweep (N=40),
                     and within-model causal splits (N=50 x 3 datasets) on Qwen3.5-4B & Qwen3.5-9B.
  - `--stage exp2`:  Permuted LongBench v2 (HotpotQA, 2WikiMQA, MuSiQue, N=60/split) across
                     Qwen3-4B (pure-Transformer control), Qwen3.5-4B, and Qwen3.5-9B with per-query JSONL.
  - `--stage exp3`:  Dedicated-H100 warm TTFT + compile latency + idealized break-even N* (N=25 x 3 repeats,
                     randomized arm order, median & p95) across all 3 models.
"""

from __future__ import annotations

import collections
import json
import os
import random
import re
import string
import time
import zipfile
from pathlib import Path
from typing import Any

import modal

APP_NAME = "lmf-kv-v2-h100"
VOL_NAME = "lmf-kv-v2-vol"
LOCAL_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .pip_install(
        "torch>=2.6.0",
        "transformers>=5.27.0",
        "accelerate>=1.5.0",
        "huggingface_hub>=0.30.0",
        "sentencepiece>=0.2.0",
        "numpy>=2.0.0",
        "scipy>=1.14.0",
    )
    .add_local_dir(str(LOCAL_ROOT / "src" / "lmf_kv"), remote_path="/root/lmf_kv")
)

SYS_PREFIX = (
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


def normalize_answer(s: str) -> str:
    s = s.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
    if "\n" in s:
        s = s.splitlines()[0].strip()
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1_single(prediction: str, ground_truth: str) -> float:
    p_toks = normalize_answer(prediction).split()
    g_toks = normalize_answer(ground_truth).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec = n_same / len(p_toks)
    rec = n_same / len(g_toks)
    return (2 * prec * rec) / (prec + rec)


def qa_f1_max(prediction: str, answers: list[str]) -> float:
    return max((qa_f1_single(prediction, gt) for gt in answers), default=0.0)


def split_position_neutral_passages(context: str) -> list[str]:
    raw_parts = re.split(r"Passage\s+\d+:\s*\n?", context)
    return [f"[Passage]\n{p.strip()}\n\n" for p in raw_parts if p.strip()]


def load_longbench_subset_remote(dataset_name: str, limit: int, seed: int = 2026) -> list[dict[str, Any]]:
    import numpy as np
    from huggingface_hub import hf_hub_download

    zp = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(zp) as zf:
        lines = zf.read(f"data/{dataset_name}.jsonl").decode("utf-8").strip().splitlines()
    rows = [json.loads(ln) for ln in lines]
    valid = []
    for i, r in enumerate(rows):
        ps = split_position_neutral_passages(r["context"])
        if len(ps) >= 2:
            valid.append(
                {
                    "orig_idx": i,
                    "id": r.get("_id", f"{dataset_name}_{i}"),
                    "question": r["input"],
                    "answers": list(r["answers"]),
                    "passages": ps,
                }
            )
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(len(valid))[:limit]
    items = []
    for idx in chosen:
        ex = valid[int(idx)]
        perm = [int(x) for x in rng.permutation(len(ex["passages"]))]
        items.append({**ex, "permuted_passages": [ex["passages"][p] for p in perm]})
    return items


def kl_and_jsd_torch(ref_logits: Any, approx_logits: Any) -> tuple[float, float, float]:
    import math
    import torch

    p_log = ref_logits[0].float()
    q_log = approx_logits[0].float()
    p_log = p_log - torch.logsumexp(p_log, dim=-1, keepdim=True)
    q_log = q_log - torch.logsumexp(q_log, dim=-1, keepdim=True)
    p = torch.exp(p_log)
    q = torch.exp(q_log)
    kl_pq = torch.sum(p * (p_log - q_log)).item()
    ent_p = (-torch.sum(p * p_log)).item()
    m_log = torch.logaddexp(p_log, q_log) - math.log(2.0)
    jsd = (0.5 * torch.sum(p * (p_log - m_log)) + 0.5 * torch.sum(q * (q_log - m_log))).item()
    return max(0.0, float(kl_pq)), max(0.0, float(jsd)), max(0.0, float(ent_p))


def bootstrap_ci_95(scores: list[float], n_boot: int = 10000, seed: int = 20261208) -> tuple[float, float, float]:
    import numpy as np

    arr = np.asarray(scores, dtype=np.float64) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(lo), 2), round(float(hi), 2)


def paired_bootstrap_diff_ci(
    scores_a: list[float], scores_b: list[float], n_boot: int = 10000, seed: int = 20261208
) -> tuple[float, float, float]:
    import numpy as np

    diff = (np.asarray(scores_a) - np.asarray(scores_b)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(diff.mean()), 2), round(float(lo), 2), round(float(hi), 2)


def paired_perm_p(scores_a: list[float], scores_b: list[float], n_perm: int = 10000, seed: int = 20261215) -> float:
    import numpy as np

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


def _load_hf_model(repo_id: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/vol/hf_cache"
    tok = AutoTokenizer.from_pretrained(repo_id)
    cfg = AutoConfig.from_pretrained(repo_id)
    if getattr(cfg, "model_type", "") == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
        )
    model.eval()
    model.requires_grad_(False)
    return model, tok


def _run_gate1_on_model(model: Any, tok: Any, label: str, items: list[dict[str, Any]], n_ctx: int) -> list[dict[str, Any]]:
    import gc
    import sys
    import torch

    sys.path.insert(0, "/root")
    from lmf_kv.acl import InMemoryAcl
    from lmf_kv.torch_engine import (
        TorchLmfKvHybridEngine,
        TorchPrefixBaselineEngine,
        _get_lin_from_cache,
        clone_dynamic_cache,
    )

    acl = InMemoryAcl()
    acl.add_user("u0", {"g0"})
    eng_full = TorchPrefixBaselineEngine(model, tok, acl, system_prefix=SYS_PREFIX)
    eng_dense = TorchLmfKvHybridEngine(
        model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=1.0,
        boundary_tokens=8, passage_tail_seam=8, gdn_storage="dense", operator_dtype=torch.float32
    )
    rows = []
    with torch.no_grad():
      for q_i, ex in enumerate(items[:n_ctx]):
        ps = ex["permuted_passages"]
        dids = [f"g1_{q_i}_p{i}" for i in range(len(ps))]
        q_suf = format_query_suffix(ex["question"])
        for did, txt in zip(dids, ps):
            acl.set_doc_acl(did, {"g0"})
            eng_full.put_document(did, txt)
            eng_dense.put_document(did, txt)

        o_f0 = eng_full.query("u0", [dids[0]], q_suf, max_tokens=8, return_logits=True)
        o_c0 = eng_dense.query("u0", [dids[0]], q_suf, mode="full", max_tokens=8, return_logits=True)
        kl_1a, _, _ = kl_and_jsd_torch(o_f0.final_logits, o_c0.final_logits)

        l0_err = 0.0
        if eng_dense.is_hybrid:
            art0 = eng_dense._tier1[eng_dense.prewarm_document("u0", dids[0])]
            art1 = eng_dense._tier1[eng_dense.prewarm_document("u0", dids[1])]
            c_seq = clone_dynamic_cache(eng_dense._sys_cache, eng_dense.text_config)
            eng_dense._run_tokens(art0.tokens + art1.tokens, c_seq)
            _, s_true = _get_lin_from_cache(c_seq, eng_dense.linear_indices[0])
            c_seam = clone_dynamic_cache(eng_dense._sys_cache, eng_dense.text_config)
            eng_dense._run_tokens(art0.tokens + art1.tokens[:8], c_seam)
            _, s_w = _get_lin_from_cache(c_seam, eng_dense.linear_indices[0])
            assert art1.tail_P is not None and art1.tail_U is not None and s_true is not None and s_w is not None
            s_pred = torch.matmul(art1.tail_P[0].float(), s_w[0].float()) + art1.tail_U[0].float()
            l0_err = float((torch.linalg.norm(s_true[0].float() - s_pred) / torch.clamp(torch.linalg.norm(s_true[0].float()), min=1e-8)).item())
            del c_seq, c_seam, s_true, s_w, s_pred

        o_full = eng_full.query("u0", dids, q_suf, max_tokens=16, return_logits=True)
        eng_dense.refresh_ratio = 1.0
        o_r1 = eng_dense.query("u0", dids, q_suf, mode="full", max_tokens=16, return_logits=True)
        kl_1c, _, _ = kl_and_jsd_torch(o_full.final_logits, o_r1.final_logits)

        rows.append(
            {
                "q_idx": q_i,
                "n_passages": len(ps),
                "single_doc_kl": round(kl_1a, 6),
                "single_doc_match": o_f0.answer_text == o_c0.answer_text,
                "layer0_tail_seam8_rel_l2": round(l0_err, 6),
                "refresh1_kl": round(kl_1c, 6),
                "refresh1_match": o_full.answer_text == o_r1.answer_text,
            }
        )
        eng_full._docs.clear()
        eng_dense._docs.clear()
        eng_dense._tier1.clear()
        gc.collect()
        torch.cuda.empty_cache()
        if q_i == 0 or (q_i + 1) % 5 == 0 or (q_i + 1) == n_ctx:
            print(
                f"  [Gate1 {label}] {q_i + 1}/{n_ctx} done | vram={torch.cuda.memory_allocated()/1e9:.2f}GB "
                f"last_r1_kl={kl_1c:.6f} l0={l0_err:.6f}",
                flush=True,
            )

    print(
        f"[Gate1 {label}] single={sum(r['single_doc_match'] for r in rows)}/{len(rows)} (max KL={max(r['single_doc_kl'] for r in rows):.6f}), "
        f"refresh1={sum(r['refresh1_match'] for r in rows)}/{len(rows)} (max KL={max(r['refresh1_kl'] for r in rows):.6f}), "
        f"max L0 seam8 relL2={max(r['layer0_tail_seam8_rel_l2'] for r in rows):.6f}",
        flush=True,
    )
    return rows


@app.function(gpu="H100", image=image, volumes={"/vol": vol}, timeout=600)
def run_gate1_remote() -> dict[str, Any]:
    import torch

    os.environ["HF_HOME"] = "/vol/hf_cache"
    t0 = time.time()
    items = load_longbench_subset_remote("2wikimqa", 10, seed=2026)
    out: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "dtype": "bfloat16", "models": {}}
    for label, repo_id, n_ctx in (
        ("Qwen3.5-4B-bf16", "Qwen/Qwen3.5-4B", 5),
        ("Qwen3-4B-bf16", "Qwen/Qwen3-4B", 3),
    ):
        model, tok = _load_hf_model(repo_id)
        out["models"][label] = _run_gate1_on_model(model, tok, label, items, n_ctx=n_ctx)
        del model, tok
        torch.cuda.empty_cache()
    out["elapsed_sec"] = round(time.time() - t0, 1)
    Path("/vol/results").mkdir(parents=True, exist_ok=True)
    Path("/vol/results/gate1_h100_bf16.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.function(gpu="H100", image=image, volumes={"/vol": vol}, timeout=2400)
def run_exp1_remote(n_passages: int = 200, n_comp: int = 40, n_causal: int = 50) -> dict[str, Any]:
    import gc
    import sys
    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    from lmf_kv.acl import InMemoryAcl
    from lmf_kv.torch_engine import TorchLmfKvHybridEngine, TorchPrefixBaselineEngine

    t0 = time.time()
    twowiki = load_longbench_subset_remote("2wikimqa", max(60, n_causal), seed=2026)
    hotpot = load_longbench_subset_remote("hotpotqa", max(60, n_causal), seed=2028)
    musique = load_longbench_subset_remote("musique", max(60, n_causal), seed=2027)

    passages_pool: list[str] = []
    seen_p: set[str] = set()
    for ds in (twowiki, hotpot):
        for ex in ds:
            for p in ex["passages"]:
                if p not in seen_p and len(p) >= 200:
                    seen_p.add(p)
                    passages_pool.append(p)

    ckpt_path = Path("/vol/results/exp1_v2_h100_bf16.json")
    Path("/vol/results").mkdir(parents=True, exist_ok=True)
    vol.reload()
    if ckpt_path.exists():
        results = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(f"[Exp1] Resuming from volume checkpoint; existing models={list(results.get('models', {}).keys())}", flush=True)
    else:
        results = {"gpu": torch.cuda.get_device_name(0), "dtype": "bfloat16", "models": {}}

    def _save_ckpt() -> None:
        results["elapsed_sec"] = round(time.time() - t0, 1)
        ckpt_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        vol.commit()

    for label, repo_id in (
        ("Qwen3.5-4B-bf16", "Qwen/Qwen3.5-4B"),
        ("Qwen3.5-9B-bf16", "Qwen/Qwen3.5-9B"),
    ):
        existing_m = results["models"].get(label, {})
        done_steps = all(
            k in existing_m for k in ("exactness_gate1", "spectrum_200_passages", "fixed_selection_compression", "causal_splits")
        ) and len(existing_m.get("causal_splits", {})) == 3
        if done_steps:
            print(f"[Exp1] Skipping already-completed model {label}", flush=True)
            continue
        model, tok = _load_hf_model(repo_id)
        m_res: dict[str, Any] = dict(existing_m)
        results["models"][label] = m_res
        # 1. Exactness Gate #1 (N=10)
        if "exactness_gate1" not in m_res:
            m_res["exactness_gate1"] = _run_gate1_on_model(model, tok, label, twowiki, n_ctx=10)
            _save_ckpt()

        # 2. 200-passage spectrum (page-256 & passage-tail w=8)
        acl = InMemoryAcl()
        acl.add_user("u0", {"g0"})
        eng_sp = None
        if "spectrum_200_passages" not in m_res:
            eng_sp = TorchLmfKvHybridEngine(
                model, tok, acl, system_prefix=SYS_PREFIX, page_size=256,
                boundary_tokens=8, passage_tail_seam=8, gdn_storage="dense", operator_dtype=torch.float32
            )
            page_rms, pass_rms = [], []
            sv_page = {r: [] for r in (4, 8, 16, 32)}
            sv_pass = {r: [] for r in (4, 8, 16, 32)}
            tr_page, tr_pass = [], []
            for p_i, txt in enumerate(passages_pool[:n_passages]):
                did = f"sp_{p_i}"
                acl.set_doc_acl(did, {"g0"})
                eng_sp.put_document(did, txt)
                art = eng_sp._tier1[eng_sp.prewarm_document("u0", did)]
                for pg in art.pages:
                    if pg.num_tokens == 256 and pg.gdn_P is not None:
                        pf = pg.gdn_P.float()
                        dk = pf.shape[-1]
                        rms = (torch.linalg.norm(pf, dim=(-2, -1)) / (dk**0.5)).cpu().numpy()
                        page_rms.append(rms)
                        if p_i < 50:
                            flat = pf.reshape(-1, dk, dk)
                            act = torch.from_numpy(rms.reshape(-1) >= 0.01).to(pf.device)
                            if act.any():
                                pa = flat[act]
                                gam = pa.diagonal(dim1=-2, dim2=-1).sum(-1) / float(dk)
                                delta = pa - gam[:, None, None] * torch.eye(dk, device=pf.device)[None]
                                tr_page.append(float((1.0 - (delta * delta).sum((-2, -1)) / torch.clamp((pa * pa).sum((-2, -1)), min=1e-12)).mean().item()))
                                s2 = torch.clamp(torch.linalg.eigvalsh(torch.bmm(delta, delta.transpose(-2, -1))).flip(-1), min=0.0)
                                tot2 = torch.clamp(s2.sum(-1), min=1e-12)
                                for r in (4, 8, 16, 32):
                                    sv_page[r].append(float((s2[:, :r].sum(-1) / tot2).mean().item()))
                if art.tail_P is not None and art.num_tokens >= 64:
                    pf = art.tail_P.float()
                    dk = pf.shape[-1]
                    rms = (torch.linalg.norm(pf, dim=(-2, -1)) / (dk**0.5)).cpu().numpy()
                    pass_rms.append(rms)
                    if p_i < 50:
                        flat = pf.reshape(-1, dk, dk)
                        act = torch.from_numpy(rms.reshape(-1) >= 0.01).to(pf.device)
                        if act.any():
                            pa = flat[act]
                            gam = pa.diagonal(dim1=-2, dim2=-1).sum(-1) / float(dk)
                            delta = pa - gam[:, None, None] * torch.eye(dk, device=pf.device)[None]
                            tr_pass.append(float((1.0 - (delta * delta).sum((-2, -1)) / torch.clamp((pa * pa).sum((-2, -1)), min=1e-12)).mean().item()))
                            s2 = torch.clamp(torch.linalg.eigvalsh(torch.bmm(delta, delta.transpose(-2, -1))).flip(-1), min=0.0)
                            tot2 = torch.clamp(s2.sum(-1), min=1e-12)
                            for r in (4, 8, 16, 32):
                                sv_pass[r].append(float((s2[:, :r].sum(-1) / tot2).mean().item()))
                eng_sp._tier1.clear()
                eng_sp._docs.clear()
                if (p_i + 1) % 50 == 0:
                    print(f"  [Spectrum {label}] {p_i + 1}/{n_passages} passages ({round(time.time()-t0,1)}s)", flush=True)

            def _summ_sp(rms_l, sv_m, tr_l):
                arr = np.stack(rms_l, axis=0)
                return {
                    "n_samples": int(arr.shape[0]),
                    "n_linear_layers": int(arr.shape[1]),
                    "n_v_heads": int(arr.shape[2]),
                    "active_frac_ge_1e-3": round(float((arr >= 1e-3).mean()), 4),
                    "active_frac_ge_1e-2": round(float((arr >= 1e-2).mean()), 4),
                    "active_frac_ge_5e-2": round(float((arr >= 5e-2).mean()), 4),
                    "pruned_frac_lt_1e-2": round(float((arr < 1e-2).mean()), 4),
                    "per_layer_active_frac_ge_1e-2": [round(float(x), 4) for x in (arr >= 1e-2).mean(axis=(0, 2))],
                    "trace_shift_energy_reduction_mean": round(float(np.mean(tr_l)), 4) if tr_l else 0.0,
                    "delta_svd_energy_captured_by_rank": {str(r): round(float(np.mean(v)), 4) if v else 0.0 for r, v in sv_m.items()},
                }

            m_res["spectrum_200_passages"] = {
                "page_256": _summ_sp(page_rms, sv_page, tr_page),
                "passage_tail_w8": _summ_sp(pass_rms, sv_pass, tr_pass),
            }
            print(f"[Spectrum {label}] page256 pruned={m_res['spectrum_200_passages']['page_256']['pruned_frac_lt_1e-2']*100:.1f}%, tail pruned={m_res['spectrum_200_passages']['passage_tail_w8']['pruned_frac_lt_1e-2']*100:.1f}%", flush=True)
            _save_ckpt()
            eng_sp = None
            gc.collect()
            torch.cuda.empty_cache()

        # 3. Fixed-selection compression & rank sweep (N=40, single-prewarm per query reusing dense page masks across configs)
        from lmf_kv.torch_engine import compress_gdn_affine

        eng_full = TorchPrefixBaselineEngine(model, tok, acl, system_prefix=SYS_PREFIX)
        eng_ref = None
        if "fixed_selection_compression" not in m_res:
            eng_ref = TorchLmfKvHybridEngine(
                model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
                boundary_tokens=8, passage_tail_seam=8, gdn_storage="dense", operator_dtype=torch.float32
            )
            comp_configs = [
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
            comp_acc = {
                c[0]: {"kl_f": [], "kl_d": [], "kv_b": 0, "st_b": 0, "op_b": 0, "tot_toks": 0}
                for c in comp_configs
            }
            for q_i, ex in enumerate(twowiki[:n_comp]):
                ps = ex["permuted_passages"]
                dids = [f"fc_{q_i}_p{i}" for i in range(len(ps))]
                q_suf = format_query_suffix(ex["question"])
                for did, txt in zip(dids, ps):
                    acl.set_doc_acl(did, {"g0"})
                    eng_full.put_document(did, txt)
                    eng_ref.put_document(did, txt)
                    eng_ref.prewarm_document("u0", did)
                of = eng_full.query("u0", dids, q_suf, max_tokens=1, return_logits=True)
                odp = eng_ref.query("u0", dids, q_suf, mode="full", max_tokens=1, return_logits=True)
                ohd = eng_ref.query("u0", dids, q_suf, mode="hypic_dense", max_tokens=1, return_logits=True)
                d2i = {d: i for i, d in enumerate(dids)}
                fmask = {(d2i[d], p) for d, p, _ in odp.selected_pages}

                orig_page_pu = {
                    (k, pg.page_idx): (pg.gdn_P, pg.gdn_U)
                    for k, art in eng_ref._tier1.items()
                    for pg in art.pages
                }
                orig_tail_pu = {
                    k: (art.tail_P, art.tail_U)
                    for k, art in eng_ref._tier1.items()
                }
                kv_b_q = eng_ref.tier1_kv_nbytes

                for cname, gran, g_st, rank_r, lmode, use_fix in comp_configs:
                    acc = comp_acc[cname]
                    acc["kv_b"] += kv_b_q
                    if gran == "page":
                        for k, art in eng_ref._tier1.items():
                            for pg in art.pages:
                                p32, u32 = orig_page_pu[(k, pg.page_idx)]
                                assert p32 is not None and u32 is not None
                                if g_st == "dense":
                                    pg.gdn_P = p32.to(torch.bfloat16)
                                    pg.gdn_U = u32.to(torch.bfloat16)
                                    pg.gdn_comp = None
                                else:
                                    pg.gdn_P = None
                                    pg.gdn_U = None
                                    pg.gdn_comp = compress_gdn_affine(p32, u32, mode=g_st, rank=rank_r, active_threshold=0.01)
                        acc["st_b"] += eng_ref.tier1_gdn_state_nbytes
                        acc["op_b"] += eng_ref.tier1_gdn_operator_nbytes if lmode != "no_gdn_prop" else 0
                    else:
                        for k, art in eng_ref._tier1.items():
                            tp32, tu32 = orig_tail_pu[k]
                            if tp32 is None or tu32 is None:
                                art.tail_P = None
                                art.tail_U = None
                                art.tail_comp = None
                            elif g_st == "dense":
                                art.tail_P = tp32.to(torch.bfloat16)
                                art.tail_U = tu32.to(torch.bfloat16)
                                art.tail_comp = None
                            else:
                                art.tail_P = None
                                art.tail_U = None
                                art.tail_comp = compress_gdn_affine(tp32, tu32, mode=g_st, rank=rank_r, active_threshold=0.01)
                        if lmode == "hypic_dense":
                            acc["st_b"] += eng_ref.tier1_hypic_dense_state_nbytes
                            acc["op_b"] += eng_ref.tier1_hypic_dense_operator_nbytes
                        elif lmode == "hypic_lowrank":
                            acc["st_b"] += eng_ref.tier1_hypic_comp_state_nbytes
                            acc["op_b"] += eng_ref.tier1_hypic_comp_operator_nbytes
                        else:
                            acc["st_b"] += eng_ref.tier1_linearkv_nbytes

                    out_c = eng_ref.query(
                        "u0", dids, q_suf, mode=lmode, max_tokens=1, return_logits=True,
                        fixed_selected_pages=fmask if use_fix else None,
                    )
                    acc["tot_toks"] += out_c.doc_tokens_total
                    acc["kl_f"].append(kl_and_jsd_torch(of.final_logits, out_c.final_logits)[0])
                    acc["kl_d"].append(kl_and_jsd_torch(odp.final_logits if gran == "page" else ohd.final_logits, out_c.final_logits)[0])

                del orig_page_pu, orig_tail_pu, of, odp, ohd
                eng_full._docs.clear()
                eng_ref._docs.clear()
                eng_ref._tier1.clear()
                torch.cuda.empty_cache()
                if (q_i + 1) % 5 == 0:
                    print(f"  [Comp {label}] {q_i + 1}/{n_comp} queries done ({round(time.time()-t0,1)}s)", flush=True)

            comp_rows = []
            for cname, gran, g_st, rank_r, lmode, use_fix in comp_configs:
                acc = comp_acc[cname]
                kv_b, st_b, op_b = acc["kv_b"], acc["st_b"], acc["op_b"]
                toks_k = max(acc["tot_toks"] / 1000.0, 1e-6)
                row = {
                    "config": cname, "granularity": gran, "rank": rank_r,
                    "kv_mib_per_1k": round((kv_b / 1048576.0) / toks_k, 2),
                    "gdn_state_mib_per_1k": round((st_b / 1048576.0) / toks_k, 2),
                    "gdn_operator_mib_per_1k": round((op_b / 1048576.0) / toks_k, 2),
                    "gdn_total_mib_per_1k": round(((st_b + op_b) / 1048576.0) / toks_k, 2),
                    "total_cache_mib_per_1k": round(((kv_b + st_b + op_b) / 1048576.0) / toks_k, 2),
                    "gdn_to_kv_ratio": round((st_b + op_b) / max(kv_b, 1), 3),
                    "kl_vs_full_mean": round(float(np.mean(acc["kl_f"])), 4),
                    "kl_vs_full_median": round(float(np.median(acc["kl_f"])), 4),
                    "kl_vs_dense_ref_mean": round(float(np.mean(acc["kl_d"])), 5),
                    "kl_vs_dense_ref_median": round(float(np.median(acc["kl_d"])), 5),
                }
                comp_rows.append(row)
                print(f"[Comp {label}] {cname:24s}: KV={row['kv_mib_per_1k']:5.2f} st={row['gdn_state_mib_per_1k']:5.2f} op={row['gdn_operator_mib_per_1k']:5.2f} | KL_full={row['kl_vs_full_mean']:.4f} KL_ref={row['kl_vs_dense_ref_mean']:.5f}", flush=True)
            m_res["fixed_selection_compression"] = comp_rows
            _save_ckpt()

        # 4. Within-model causal attribution splits (N=50 x 3 datasets)
        m_res.setdefault("causal_splits", {})
        eng_cs = TorchLmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256,
            gdn_storage="lowrank_int8", lowrank_r=16, passage_tail_seam=None, build_page_gdn=False
        )
        for ds_name, ds_items in (("2wikimqa", twowiki), ("hotpotqa", hotpot), ("musique", musique)):
            if ds_name in m_res["causal_splits"]:
                print(f"[Causal {label} {ds_name}] skipping already-completed split", flush=True)
                continue
            arms = ("Full-Prefill", "Causal-ResetGDN-Only", "Causal-BlockAttn-Only")
            f1s = {a: [] for a in arms}
            ags = {a: [] for a in arms}
            kls = {a: [] for a in arms}
            crows = []
            for q_i, ex in enumerate(ds_items[:n_causal]):
                ps = ex["permuted_passages"]
                dids = [f"cs_{ds_name}_{q_i}_p{i}" for i in range(len(ps))]
                q_suf = format_query_suffix(ex["question"])
                for did, txt in zip(dids, ps):
                    acl.set_doc_acl(did, {"g0"})
                    eng_full.put_document(did, txt)
                    eng_cs.put_document(did, txt)
                    eng_cs.prewarm_document("u0", did)
                of = eng_full.query("u0", dids, q_suf, max_tokens=24, return_logits=True)
                org = eng_cs.query("u0", dids, q_suf, mode="causal_reset_gdn", max_tokens=24, return_logits=True)
                oba = eng_cs.query("u0", dids, q_suf, mode="causal_block_attn", max_tokens=24, return_logits=True)
                qrow = {"q_idx": q_i, "id": ex["id"], "arms": {}}
                for an, out_a in (("Full-Prefill", of), ("Causal-ResetGDN-Only", org), ("Causal-BlockAttn-Only", oba)):
                    f1 = qa_f1_max(out_a.answer_text, ex["answers"])
                    ag = qa_f1_single(out_a.answer_text, of.answer_text)
                    kl = kl_and_jsd_torch(of.final_logits, out_a.final_logits)[0]
                    f1s[an].append(f1)
                    ags[an].append(ag)
                    kls[an].append(kl)
                    qrow["arms"][an] = {"ans": out_a.answer_text, "f1": round(f1, 4), "kl": round(kl, 4)}
                crows.append(qrow)
                eng_full._docs.clear()
                eng_cs._docs.clear()
                eng_cs._tier1.clear()
            summ = {}
            for a in arms:
                fm, flo, fhi = bootstrap_ci_95(f1s[a])
                dm, dlo, dhi = paired_bootstrap_diff_ci(f1s[a], f1s["Full-Prefill"])
                summ[a] = {
                    "f1_mean": fm, "f1_ci95": [flo, fhi],
                    "f1_diff_vs_full": dm, "f1_diff_vs_full_ci95": [dlo, dhi],
                    "agree_full_f1": round(100.0 * float(np.mean(ags[a])), 2),
                    "kl_mean": round(float(np.mean(kls[a])), 4),
                    "kl_median": round(float(np.median(kls[a])), 4),
                }
            m_res["causal_splits"][ds_name] = {"n": len(crows), "summary": summ, "rows": crows}
            print(
                f"[Causal {label} {ds_name}] Full={summ['Full-Prefill']['f1_mean']:.2f}%, "
                f"ResetGDN={summ['Causal-ResetGDN-Only']['f1_mean']:.2f}% ({summ['Causal-ResetGDN-Only']['f1_diff_vs_full']:+.2f}), "
                f"BlockAttn={summ['Causal-BlockAttn-Only']['f1_mean']:.2f}% ({summ['Causal-BlockAttn-Only']['f1_diff_vs_full']:+.2f})",
                flush=True,
            )
            _save_ckpt()

        _save_ckpt()
        del model, tok, eng_sp, eng_full, eng_ref, eng_cs
        gc.collect()
        torch.cuda.empty_cache()

    return results


@app.function(gpu="H100", image=image, volumes={"/vol": vol}, timeout=3600)
def run_exp2_model_remote(label: str, repo_id: str, is_hybrid: bool, n_per_ds: int = 60) -> dict[str, Any]:
    """Run one model across all 3 LongBench datasets (HotpotQA, 2WikiMQA, MuSiQue, N=60 each = 180/model) + per-query JSONL with per-dataset resume."""
    import gc
    import sys
    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    from lmf_kv.acl import InMemoryAcl
    from lmf_kv.torch_engine import TorchLmfKvHybridEngine, TorchPrefixBaselineEngine

    t0 = time.time()
    vol.reload()
    model, tok = _load_hf_model(repo_id)
    datasets = (
        ("hotpotqa", load_longbench_subset_remote("hotpotqa", n_per_ds, seed=2028)),
        ("2wikimqa", load_longbench_subset_remote("2wikimqa", n_per_ds, seed=2026)),
        ("musique", load_longbench_subset_remote("musique", n_per_ds, seed=2027)),
    )

    if is_hybrid:
        arm_specs = [
            ("Full-Prefill", "full", "full", 1.0, 0),
            ("Prefix-Only (d0)", "prefix", "prefix", 0.9, 0),
            ("Zero-Refresh (lr16)", "unified", "zero", 0.0, 0),
            ("LinearKV (w=0)", "unified", "linearkv_zero", 0.0, 0),
            ("LinearKV + Seam (w=32)", "unified", "linearkv_seam", 0.0, 32),
            ("HYPIC-Dense (w=32)", "unified", "hypic_dense", 0.0, 32),
            ("HYPIC-LowRank16 (w=32)", "unified", "hypic_lowrank", 0.0, 32),
            ("CacheBlend-style NoGDN (15%)", "unified", "cacheblend_no_gdn", 0.15, 0),
            ("CacheBlend-style GDN (15%)", "unified", "cacheblend", 0.15, 0),
            ("QuerySelect-NoGDN (15%)", "unified", "no_gdn_prop", 0.15, 0),
            ("QuerySelect-GDN (15%)", "unified", "full", 0.15, 0),
            ("QuerySelect-GDN (25%)", "unified", "full", 0.25, 0),
        ]
    else:
        arm_specs = [
            ("Full-Prefill", "full", "full", 1.0, 0),
            ("Prefix-Only (d0)", "prefix", "prefix", 0.9, 0),
            ("Zero-Refresh", "pure", "zero", 0.0, 0),
            ("EPIC-style Seam (w=32)", "pure", "boundary", 0.0, 32),
            ("EPIC-style Wide Seam (15%)", "pure", "cacheblend_token", 0.15, 0),
            ("CacheBlend-style Page (15%)", "pure", "cacheblend", 0.15, 0),
            ("QuerySelect-Page (15%)", "pure", "full", 0.15, 0),
            ("QuerySelect-Page (25%)", "pure", "full", 0.25, 0),
        ]

    Path("/vol/results").mkdir(parents=True, exist_ok=True)
    safe_lbl = label.replace("/", "_")
    out_json_path = Path(f"/vol/results/exp2_v2_{safe_lbl}.json")
    if out_json_path.exists():
        prev = json.loads(out_json_path.read_text(encoding="utf-8"))
        out_model: dict[str, Any] = prev
        out_model.setdefault("datasets", {})
        print(f"[Exp2 {label}] Resuming from volume checkpoint; done_datasets={list(out_model['datasets'].keys())}", flush=True)
    else:
        out_model = {"model_id": repo_id, "label": label, "is_hybrid": is_hybrid, "gpu": torch.cuda.get_device_name(0), "datasets": {}}

    for ds_name, items in datasets:
        if ds_name in out_model["datasets"] and out_model["datasets"][ds_name].get("n") == len(items):
            print(f"[Exp2 {label} {ds_name}] skipping already-completed dataset (n={len(items)})", flush=True)
            continue
        ds_jsonl_path = Path(f"/vol/results/exp2_v2_{safe_lbl}_{ds_name}_rows.jsonl")
        with ds_jsonl_path.open("w", encoding="utf-8") as rows_fp:
            arm_names = [a[0] for a in arm_specs]
            f1s = {a: [] for a in arm_names}
            ags = {a: [] for a in arm_names}
            kls = {a: [] for a in arm_names}
            jsds = {a: [] for a in arm_names}
            recs = {a: [] for a in arm_names}
            kv_b = {a: 0 for a in arm_names}
            st_b = {a: 0 for a in arm_names}
            op_b = {a: 0 for a in arm_names}
            dtoks = {a: 0 for a in arm_names}

            acl = InMemoryAcl()
            acl.add_user("u0", {"g0"})
            eng_full = TorchPrefixBaselineEngine(model, tok, acl, system_prefix=SYS_PREFIX)
            eng_pref = TorchPrefixBaselineEngine(model, tok, acl, system_prefix=SYS_PREFIX)

            engines: dict[str, TorchLmfKvHybridEngine] = {}
            if is_hybrid:
                # Single unified engine compiles page_lr + exit_gdn_S + dense/lr16 tail(w=32) in ONE forward pass per passage!
                engines["unified"] = TorchLmfKvHybridEngine(
                    model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
                    boundary_tokens=32, passage_tail_seam=32, gdn_storage="lowrank_int8", lowrank_r=16,
                    operator_dtype=torch.bfloat16, build_page_gdn=True, build_both_tail=True,
                )
            else:
                engines["pure"] = TorchLmfKvHybridEngine(
                    model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
                    boundary_tokens=32, passage_tail_seam=None
                )

            for q_i, ex in enumerate(items):
                ps = ex["permuted_passages"]
                dids = [f"{ds_name}_q{q_i}_p{i}" for i in range(len(ps))]
                q_suf = format_query_suffix(ex["question"])
                for did, txt in zip(dids, ps):
                    acl.set_doc_acl(did, {"g0"})
                    eng_full.put_document(did, txt)
                    eng_pref.put_document(did, txt)
                    for e in engines.values():
                        e.put_document(did, txt)
                        e.prewarm_document("u0", did)
                eng_pref.prewarm_prefix(dids[0])

                o_full = eng_full.query("u0", dids, q_suf, max_tokens=24, return_logits=True)
                o_pref = eng_pref.query("u0", dids, q_suf, use_prefix_d0=True, max_tokens=24, return_logits=True)

                for aname, egrp, lmode, rrat, bw in arm_specs:
                    if egrp == "full":
                        out_a = o_full
                        kb = sb = ob = 0
                    elif egrp == "prefix":
                        out_a = o_pref
                        kb = sb = ob = 0
                    else:
                        eng_m = engines[egrp]
                        eng_m.refresh_ratio = rrat if rrat > 0.0 else None
                        if bw > 0:
                            eng_m.boundary_tokens = bw
                        out_a = eng_m.query("u0", dids, q_suf, mode=lmode, max_tokens=24, return_logits=True)
                        kb = eng_m.tier1_kv_nbytes
                        if not is_hybrid:
                            sb = ob = 0
                        elif lmode in ("linearkv_zero", "linearkv_seam"):
                            sb, ob = eng_m.tier1_linearkv_nbytes, 0
                        elif lmode == "hypic_dense":
                            sb, ob = eng_m.tier1_hypic_dense_state_nbytes, eng_m.tier1_hypic_dense_operator_nbytes
                        elif lmode == "hypic_lowrank":
                            sb, ob = eng_m.tier1_hypic_comp_state_nbytes, eng_m.tier1_hypic_comp_operator_nbytes
                        elif lmode in ("no_gdn_prop", "cacheblend_no_gdn"):
                            sb, ob = eng_m.tier1_gdn_state_nbytes, 0
                        else:
                            sb, ob = eng_m.tier1_gdn_state_nbytes, eng_m.tier1_gdn_operator_nbytes

                    f1 = qa_f1_max(out_a.answer_text, ex["answers"])
                    ag = qa_f1_single(out_a.answer_text, o_full.answer_text)
                    kl, jsd, _ = kl_and_jsd_torch(o_full.final_logits, out_a.final_logits)
                    rf = out_a.doc_tokens_recomputed / max(1, out_a.doc_tokens_total)
                    f1s[aname].append(f1)
                    ags[aname].append(ag)
                    kls[aname].append(kl)
                    jsds[aname].append(jsd)
                    recs[aname].append(rf)
                    kv_b[aname] += kb
                    st_b[aname] += sb
                    op_b[aname] += ob
                    dtoks[aname] += out_a.doc_tokens_total
                    rows_fp.write(
                        json.dumps(
                            {
                                "model": label, "dataset": ds_name, "q_idx": q_i, "id": ex["id"],
                                "arm": aname, "pred": out_a.answer_text, "f1": round(f1, 4),
                                "agree_full": round(ag, 4), "kl": round(kl, 4), "jsd": round(jsd, 4),
                                "recomp_frac": round(rf, 4),
                            }
                        ) + "\n"
                    )

                eng_full._docs.clear()
                eng_pref._docs.clear()
                eng_pref._prefix_cache.clear()
                for e in engines.values():
                    e._docs.clear()
                    e._tier1.clear()
                if (q_i + 1) % 10 == 0:
                    torch.cuda.empty_cache()
                if (q_i + 1) % 20 == 0:
                    print(f"  [{label} {ds_name}] {q_i + 1}/{len(items)} done ({round(time.time()-t0,1)}s)", flush=True)

            # Summaries & Holm-Bonferroni paired permutation tests
            ds_summ: dict[str, Any] = {}
            for aname in arm_names:
                fm, flo, fhi = bootstrap_ci_95(f1s[aname])
                dm, dlo, dhi = paired_bootstrap_diff_ci(f1s[aname], f1s["Full-Prefill"])
                tk = max(dtoks[aname] / 1000.0, 1e-6)
                ds_summ[aname] = {
                    "f1_mean": fm, "f1_ci95": [flo, fhi],
                    "f1_diff_vs_full": dm, "f1_diff_vs_full_ci95": [dlo, dhi],
                    "agree_full_f1": round(100.0 * float(np.mean(ags[aname])), 2),
                    "kl_mean": round(float(np.mean(kls[aname])), 4),
                    "kl_median": round(float(np.median(kls[aname])), 4),
                    "jsd_mean": round(float(np.mean(jsds[aname])), 4),
                    "recomp_pct": round(100.0 * float(np.mean(recs[aname])), 2),
                    "kv_mib_per_1k": round((kv_b[aname] / 1048576.0) / tk, 2),
                    "gdn_state_mib_per_1k": round((st_b[aname] / 1048576.0) / tk, 2),
                    "gdn_operator_mib_per_1k": round((op_b[aname] / 1048576.0) / tk, 2),
                    "gdn_total_mib_per_1k": round(((st_b[aname] + op_b[aname]) / 1048576.0) / tk, 2),
                }
                print(
                    f"  [{label} {ds_name}] {aname:30s}: F1={fm:5.2f}% [{flo:.1f},{fhi:.1f}] "
                    f"Agree={ds_summ[aname]['agree_full_f1']:5.1f}% KL={ds_summ[aname]['kl_mean']:.3f} "
                    f"Recomp={ds_summ[aname]['recomp_pct']:5.1f}% GDN={ds_summ[aname]['gdn_total_mib_per_1k']:5.2f}",
                    flush=True,
                )

            raw_p: dict[str, float] = {}
            if is_hybrid:
                contrasts = {
                    "qs_gdn15_vs_hypic_dense32": ("QuerySelect-GDN (15%)", "HYPIC-Dense (w=32)"),
                    "qs_gdn15_vs_hypic_lr32": ("QuerySelect-GDN (15%)", "HYPIC-LowRank16 (w=32)"),
                    "qs_gdn15_vs_linearkv32": ("QuerySelect-GDN (15%)", "LinearKV + Seam (w=32)"),
                    "qs_gdn15_vs_qs_nogdn15": ("QuerySelect-GDN (15%)", "QuerySelect-NoGDN (15%)"),
                    "qs_gdn15_vs_cb_gdn15": ("QuerySelect-GDN (15%)", "CacheBlend-style GDN (15%)"),
                    "hypic_dense32_vs_linearkv32": ("HYPIC-Dense (w=32)", "LinearKV + Seam (w=32)"),
                    "hypic_lr32_vs_hypic_dense32": ("HYPIC-LowRank16 (w=32)", "HYPIC-Dense (w=32)"),
                    "qs_gdn15_vs_full": ("QuerySelect-GDN (15%)", "Full-Prefill"),
                }
            else:
                contrasts = {
                    "qs_page15_vs_epic32": ("QuerySelect-Page (15%)", "EPIC-style Seam (w=32)"),
                    "qs_page15_vs_epic_wide15": ("QuerySelect-Page (15%)", "EPIC-style Wide Seam (15%)"),
                    "qs_page15_vs_cb_page15": ("QuerySelect-Page (15%)", "CacheBlend-style Page (15%)"),
                    "qs_page15_vs_full": ("QuerySelect-Page (15%)", "Full-Prefill"),
                }
            for ck, (a1, a2) in contrasts.items():
                raw_p[ck] = paired_perm_p(f1s[a1], f1s[a2])
            out_model["datasets"][ds_name] = {
                "n": len(items), "arms": ds_summ,
                "p_raw": {k: round(v, 5) for k, v in raw_p.items()},
                "p_holm": holm_correct(raw_p),
            }
        out_json_path.write_text(json.dumps(out_model, indent=2), encoding="utf-8")
        vol.commit()

    # Merge per-dataset JSONLs into one unified per-model JSONL
    merged_jsonl = Path(f"/vol/results/exp2_v2_{safe_lbl}_rows.jsonl")
    with merged_jsonl.open("w", encoding="utf-8") as mfp:
        for ds_name, _ in datasets:
            p_ds = Path(f"/vol/results/exp2_v2_{safe_lbl}_{ds_name}_rows.jsonl")
            if p_ds.exists():
                mfp.write(p_ds.read_text(encoding="utf-8"))
    out_model["elapsed_sec"] = round(time.time() - t0, 1)
    out_json_path.write_text(json.dumps(out_model, indent=2), encoding="utf-8")
    vol.commit()
    return out_model


@app.function(gpu="H100", image=image, volumes={"/vol": vol}, timeout=1500)
def run_exp3_timing_remote(n_queries: int = 25, n_repeats: int = 3) -> dict[str, Any]:
    """Isolated dedicated-H100 TTFT, compile latency, and break-even N* benchmark (randomized arm order)."""
    import gc
    import sys
    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    from lmf_kv.acl import InMemoryAcl
    from lmf_kv.torch_engine import TorchLmfKvHybridEngine, TorchPrefixBaselineEngine

    t0 = time.time()
    items = load_longbench_subset_remote("hotpotqa", n_queries + 2, seed=2028)
    out_all: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "dtype": "bfloat16", "n_queries": n_queries, "n_repeats": n_repeats, "models": {}}
    rng = random.Random(20261215)

    for label, repo_id, is_hybrid in (
        ("Qwen3-4B-bf16", "Qwen/Qwen3-4B", False),
        ("Qwen3.5-4B-bf16", "Qwen/Qwen3.5-4B", True),
        ("Qwen3.5-9B-bf16", "Qwen/Qwen3.5-9B", True),
    ):
        model, tok = _load_hf_model(repo_id)
        acl = InMemoryAcl()
        acl.add_user("u0", {"g0"})
        eng_full = TorchPrefixBaselineEngine(model, tok, acl, system_prefix=SYS_PREFIX)
        eng_pref = TorchPrefixBaselineEngine(model, tok, acl, system_prefix=SYS_PREFIX)
        eng_page = TorchLmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=0.15,
            boundary_tokens=32, passage_tail_seam=None, gdn_storage="lowrank_int8", lowrank_r=16,
            build_page_gdn=is_hybrid,
        )
        eng_hyp = TorchLmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=None,
            boundary_tokens=32, passage_tail_seam=32, gdn_storage="lowrank_int8", lowrank_r=16,
            build_page_gdn=False,
        ) if is_hybrid else None
        eng_lkv = TorchLmfKvHybridEngine(
            model, tok, acl, system_prefix=SYS_PREFIX, page_size=256, refresh_ratio=None,
            boundary_tokens=32, passage_tail_seam=None, gdn_storage="lowrank_int8", lowrank_r=16,
            build_page_gdn=False,
        ) if is_hybrid else None

        # Warmup CUDA kernels on 1 query (excluded from stats)
        wex = items[0]
        wdids = [f"w_p{i}" for i in range(len(wex["permuted_passages"]))]
        wq = format_query_suffix(wex["question"])
        for did, txt in zip(wdids, wex["permuted_passages"]):
            acl.set_doc_acl(did, {"g0"})
            eng_full.put_document(did, txt)
            eng_pref.put_document(did, txt)
            eng_page.put_document(did, txt)
            eng_page.prewarm_document("u0", did)
            if eng_hyp:
                eng_hyp.put_document(did, txt)
                eng_hyp.prewarm_document("u0", did)
            if eng_lkv:
                eng_lkv.put_document(did, txt)
                eng_lkv.prewarm_document("u0", did)
        eng_pref.prewarm_prefix(wdids[0])
        _ = eng_full.query("u0", wdids, wq, max_tokens=1)
        _ = eng_page.query("u0", wdids, wq, mode="full", max_tokens=1)
        if eng_hyp:
            _ = eng_hyp.query("u0", wdids, wq, mode="hypic_lowrank", max_tokens=1)
        if eng_lkv:
            _ = eng_lkv.query("u0", wdids, wq, mode="linearkv_seam", max_tokens=1)
        eng_full._docs.clear(); eng_pref._docs.clear(); eng_pref._prefix_cache.clear()
        eng_page._docs.clear(); eng_page._tier1.clear()
        if eng_hyp:
            eng_hyp._docs.clear(); eng_hyp._tier1.clear()
        if eng_lkv:
            eng_lkv._docs.clear(); eng_lkv._tier1.clear()

        arms = (
            ["Full-Prefill", "Prefix-Only (d0)", "LinearKV + Seam (w=32)", "HYPIC-LowRank16 (w=32)", "QuerySelect-GDN (15%)", "QuerySelect-GDN (25%)"]
            if is_hybrid
            else ["Full-Prefill", "Prefix-Only (d0)", "EPIC-style Seam (w=32)", "QuerySelect-Page (15%)", "QuerySelect-Page (25%)"]
        )
        ttft_map: dict[str, list[float]] = {a: [] for a in arms}
        comp_page_ms, comp_hyp_ms, comp_lkv_ms, doc_tok_counts = [], [], [], []

        for q_i, ex in enumerate(items[1 : n_queries + 1]):
            ps = ex["permuted_passages"]
            dids = [f"t_{q_i}_p{i}" for i in range(len(ps))]
            q_suf = format_query_suffix(ex["question"])
            q_comp_p = 0.0
            q_comp_h = 0.0
            q_comp_l = 0.0
            q_toks = 0
            for did, txt in zip(dids, ps):
                acl.set_doc_acl(did, {"g0"})
                eng_full.put_document(did, txt)
                eng_pref.put_document(did, txt)
                eng_page.put_document(did, txt)
                k1 = eng_page.prewarm_document("u0", did)
                q_comp_p += eng_page._tier1[k1].compile_ms
                q_toks += eng_page._tier1[k1].num_tokens
                if eng_hyp:
                    eng_hyp.put_document(did, txt)
                    k2 = eng_hyp.prewarm_document("u0", did)
                    q_comp_h += eng_hyp._tier1[k2].compile_ms
                if eng_lkv:
                    eng_lkv.put_document(did, txt)
                    k3 = eng_lkv.prewarm_document("u0", did)
                    q_comp_l += eng_lkv._tier1[k3].compile_ms
            eng_pref.prewarm_prefix(dids[0])
            comp_page_ms.append(q_comp_p)
            if eng_hyp:
                comp_hyp_ms.append(q_comp_h)
            if eng_lkv:
                comp_lkv_ms.append(q_comp_l)
            doc_tok_counts.append(q_toks)

            for _rep in range(n_repeats):
                order = list(arms)
                rng.shuffle(order)
                for aname in order:
                    if aname == "Full-Prefill":
                        o = eng_full.query("u0", dids, q_suf, max_tokens=1)
                    elif aname == "Prefix-Only (d0)":
                        o = eng_pref.query("u0", dids, q_suf, use_prefix_d0=True, max_tokens=1)
                    elif aname == "LinearKV + Seam (w=32)":
                        assert eng_lkv is not None
                        o = eng_lkv.query("u0", dids, q_suf, mode="linearkv_seam", max_tokens=1)
                    elif aname == "HYPIC-LowRank16 (w=32)":
                        assert eng_hyp is not None
                        o = eng_hyp.query("u0", dids, q_suf, mode="hypic_lowrank", max_tokens=1)
                    elif aname == "EPIC-style Seam (w=32)":
                        o = eng_page.query("u0", dids, q_suf, mode="boundary", max_tokens=1)
                    elif aname in ("QuerySelect-GDN (15%)", "QuerySelect-Page (15%)"):
                        eng_page.refresh_ratio = 0.15
                        o = eng_page.query("u0", dids, q_suf, mode="full", max_tokens=1)
                    else:
                        eng_page.refresh_ratio = 0.25
                        o = eng_page.query("u0", dids, q_suf, mode="full", max_tokens=1)
                    ttft_map[aname].append(o.ttft_ms)

            eng_full._docs.clear(); eng_pref._docs.clear(); eng_pref._prefix_cache.clear()
            eng_page._docs.clear(); eng_page._tier1.clear()
            if eng_hyp:
                eng_hyp._docs.clear(); eng_hyp._tier1.clear()
            if eng_lkv:
                eng_lkv._docs.clear(); eng_lkv._tier1.clear()

        full_med = float(np.median(ttft_map["Full-Prefill"]))
        med_comp_p = float(np.median(comp_page_ms))
        med_comp_h = float(np.median(comp_hyp_ms)) if comp_hyp_ms else med_comp_p
        med_comp_l = float(np.median(comp_lkv_ms)) if comp_lkv_ms else med_comp_p
        m_summ: dict[str, Any] = {
            "median_doc_tokens": int(np.median(doc_tok_counts)),
            "compile_page_median_ms": round(med_comp_p, 2),
            "compile_hypic_median_ms": round(med_comp_h, 2),
            "compile_linearkv_median_ms": round(med_comp_l, 2),
            "arms": {},
        }
        for a in arms:
            arr = np.asarray(ttft_map[a])
            med = float(np.median(arr))
            p95 = float(np.percentile(arr, 95))
            speedup = full_med / max(med, 1e-6)
            save_ms = full_med - med
            if "LinearKV" in a:
                c_ms = med_comp_l
            elif "HYPIC" in a:
                c_ms = med_comp_h
            else:
                c_ms = med_comp_p
            be = (c_ms / save_ms) if (save_ms > 0 and a not in ("Full-Prefill", "Prefix-Only (d0)")) else None
            m_summ["arms"][a] = {
                "ttft_median_ms": round(med, 2),
                "ttft_p95_ms": round(p95, 2),
                "speedup_vs_full": round(speedup, 2),
                "breakeven_queries": round(be, 2) if be is not None else None,
            }
            print(f"[Timing {label}] {a:25s}: med={med:6.1f}ms p95={p95:6.1f}ms ({speedup:4.2f}x) N*={be if be else '-'}", flush=True)
        out_all["models"][label] = m_summ
        del model, tok
        torch.cuda.empty_cache()

    out_all["elapsed_sec"] = round(time.time() - t0, 1)
    Path("/vol/results").mkdir(parents=True, exist_ok=True)
    Path("/vol/results/exp3_v2_h100_timing.json").write_text(json.dumps(out_all, indent=2))
    vol.commit()
    return out_all


@app.local_entrypoint()
def main(stage: str = "gate1") -> None:
    res_dir = LOCAL_ROOT / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    if stage == "gate1":
        res = run_gate1_remote.remote()
        p = res_dir / "gate1_h100_bf16.json"
        p.write_text(json.dumps(res, indent=2))
        print(f"Saved {p}")
    elif stage == "exp1":
        res = run_exp1_remote.remote()
        p = res_dir / "exp1_v2_h100_bf16.json"
        p.write_text(json.dumps(res, indent=2))
        print(f"Saved {p}")
    elif stage == "exp2":
        specs = [
            ("Qwen3-4B-bf16", "Qwen/Qwen3-4B", False),
            ("Qwen3.5-4B-bf16", "Qwen/Qwen3.5-4B", True),
            ("Qwen3.5-9B-bf16", "Qwen/Qwen3.5-9B", True),
        ]
        # Spawn all 3 models in parallel on Modal H100s (same total GPU-seconds, 3x faster wall time!)
        handles = [(lbl, run_exp2_model_remote.spawn(lbl, rid, is_h, 60)) for lbl, rid, is_h in specs]
        all_m = {}
        for lbl, h in handles:
            r = h.get()
            all_m[lbl] = r
            (res_dir / f"exp2_v2_{lbl}.json").write_text(json.dumps(r, indent=2))
        p = res_dir / "exp2_v2_h100_bf16.json"
        p.write_text(json.dumps({"models": all_m}, indent=2))
        print(f"Saved {p}")
    elif stage == "exp3":
        res = run_exp3_timing_remote.remote()
        p = res_dir / "exp3_v2_h100_timing.json"
        p.write_text(json.dumps(res, indent=2))
        print(f"Saved {p}")
    else:
        raise ValueError(f"Unknown stage: {stage}")
