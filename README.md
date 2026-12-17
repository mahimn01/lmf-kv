# What Limits Affine State Compression in Hybrid Context Caches? (`lmf-kv`)

**Author:** Mahimn Patel (University of Toronto)  
**Working Paper:** [`paper/main_preprint.pdf`](paper/main_preprint.pdf) *(ICLR 2027 format; main text $\le 8$ pages + references & appendices)*  
**Hardware & Stack:** Unquantized `bfloat16` PyTorch (`torch>=2.6`, `transformers>=5.27`, SDPA) on NVIDIA H100 80GB HBM3 (`Exp1` ran on NVIDIA H200 in identical `bfloat16`), evaluated across **`Qwen/Qwen3.5-4B`**, **`Qwen/Qwen3.5-9B`** (32-layer 3:1 `GatedDeltaNet`--RoPE hybrids), and **`Qwen/Qwen3-4B`** (36-layer pure-Transformer control) on permuted `LongBench` (snapshot `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`) **`HotpotQA`**, **`2WikiMultihopQA`**, and **`MuSiQue`** (`N = 60`/split, `180` queries/model, `540` end-to-end model--query cases; `300` cache-substitution diagnostics; `200` `2Wiki` profiling passages).

---

## 1. Bounded Empirical Findings (Unquantized `bfloat16`)

1. **Cache-Substitution Diagnostics (`Exp1`, `N = 50 x 3` splits x `2` hybrids = `300` cases, NVIDIA H200):**
   - Resetting GDN and `Conv1d` state at passage boundaries under sequential full attention (`ResetGDN`) drops F1 by **`-15.64` to `-20.67`** on `Qwen3.5-4B` and **`-9.25` to `-25.04`** on `Qwen3.5-9B` (note: `9B` `MuSiQue`'s 95% CI includes zero, `[-21.2, +2.2]`).
   - Reconstructing all documents' full-attention KV (including `d0`) from independently compiled RoPE-shifted caches while clamping final GDN/conv state to an unrestricted document-segment pass (`IsolatedKV-Splice`) drops F1 by **`-15.24` to `-24.13`** (`4B`) and **`-14.26` to `-30.43`** (`9B`).
   - `IsolatedKV-Splice` is a question-time cache substitution diagnostic, *not* a true block-masked encoding intervention.

2. **768-Head Operator Spectrum, 11-Mode Compression Sweep, and Like-for-Like Storage Ledger (`Exp1`, `200` original `2Wiki` passages $\ge 64$ tokens, `N = 40` fixed-selection):**
   - **`50.1%–51.3%`** of head--span observations (`768` heads/span; `407,808` page and `153,600` tail observations per checkpoint) on 256-token pages (**`54.6%–56.4%`** on passage tails with the first 8 tokens excluded; `198` tails remain $\ge 64$ tokens) fall below `||P_h||_F / sqrt(128) < 0.01`. Below-threshold observations skip low-rank residual factors on that span while retaining and applying their `fp16` scalar $\gamma_h$ (`1,536 B/span`).
   - Ideal `float32` trace shift removes **`95.0%–95.1%`** (page) / **`91.7%–91.8%`** (tail) of active energy on the first `50` passages (`49` tails $\ge 64$ tok); ideal rank-16 SVD captures **`86.3%–86.5%`** (page) / **`79.4%–79.85%`** (tail) of residual energy.
   - Rank-16 `int8` randomized subspace factorization (`LowRank16-int8`, rounding $\gamma_h$ to `fp16` before subtraction) compresses propagator payloads **`14.2x–14.5x`** on pages and **`15.9x–16.5x`** on passage tails across the four dense-vs.-LR16 operator ratios (from rounded table payloads; all `11` source-compatible fixed-selection modes reported; note `Tail LR8` beats `Tail LR16` on mean `KL_ref`, and one incompatible `Exp1` `passage_linearkv_w8` row is explicitly withdrawn in Paper Appendix C).
   - **Hard storage bottlenecks (like-for-like logical bytes):** On `9B` `Exp1` 256-token `Page-LR16` (`70.49 MiB/1k`), `int8` additive state $U$ (`55.85 MiB/1k`, **`79.2%`**) plus `Conv1d` (`6.87 MiB/1k`, **`9.8%`**) absorb **`89.0%`** of active GDN payload (`Exp1`'s own `fp32` exit states would add `+6.49` fixed / `+64.40 MiB/1k` arbitrary-order). Across `2,205,800` `Exp2` `9B` passage-cache tokens, active GDN shrinks **`3.27x`** (`HYPIC-Dense` `39.34` $\to$ `HYPIC-LR16` `12.03 MiB/1k`), but charging both arms identically for precomputed arbitrary-order `bfloat16` document exits (`+19.10 MiB/1k` token-weighted; `+14.97–33.16` per split) and full-attention KV (`31.25 MiB/1k`) lowers total logical cache reduction to **`1.44x`** (`89.68` $\to$ `62.38 MiB/1k`, **`-30.4%`**; per-split `LR16` GDN `24.36–54.17 MiB/1k`). Note that `Exit-Overwrite` controls already include every passage's `24 MiB` `bf16` exit state $S$ + `Conv1d` (`22.80` macro mean; `35.23` on `2Wiki` already includes `33.16` of $S$).
   - **Internal-plan Gate #1:** Failed its internal-plan `0.001` `Layer-0` relative-$L_2$ target on all `10/10` (`4B`, max `0.0048`) and `10/10` (`9B`, max `0.0034`) hybrid cases and `4B` exact-string checks (`7/10`, `9/10`), while passing all KL `< 0.01` checks. Treated as an exploratory `bfloat16` check alongside CPU tests verifying the `float64` left-action recurrence (`< 10^{-11}`) and production `float32` `_extract_gdn_affine_batched` against that `float64` reference (`< 10^{-5}`).

3. **End-to-End Permuted `LongBench` QA (`Exp2`, `N = 60 x 3` = `180`/model, custom extractive prompt, greedy decoding, `max_new_tokens=24`):**
   - **Pure-Transformer `Qwen3-4B`:** `Wide Seam (15%)` leads approximate arms (`35.15%` pooled F1), raising `Agree-F1` (`+19.7`, Holm $p < 10^{-3}$) and cutting KL (`-1.687`, Holm $p = 0.006$) vs. `QuerySelect-Page (15%)`, while the pooled F1 contrast (`+4.45`, Holm $p = 0.348$) is unresolved.
   - **Hybrid `Qwen3.5-4B`:** Passage transport (`HYPIC-Dense` `43.02%`, `HYPIC-LowRank16` `42.06%`) beats our local seam-then-overwrite control (`Exit-Overwrite+Seam`, distinct from published `LinearKV` Algorithm 1) by **`+9.44`** and **`+8.49` F1** (MC Holm $p = 0.001, 0.004$; exact sign-flip Holm $p < 10^{-3}, 0.005$).
   - **Hybrid `Qwen3.5-9B`:** `QuerySelect-GDN` (mean `16.53%`/`27.94%` of relocated tokens, exceeding `15%`/`25%` of relocated tokens on at least `139/180` [`139–141`] and `157/180` [`157–158`] cases; `Q25` uses **`7.31x`** the mean per-question refresh fraction and **`~10.75x`** [`541.5k` vs. `50.4k`] the aggregate sum of live document tokens of `w=32` seams; suffix is `67.9%` non-question framing) beats `Exit-Overwrite+Seam` at `15%` (`+9.17`, MC Holm $p = 0.042$; exact $0.036$) and `25%` (`+10.59`, Holm $p = 0.011$) and beats `HYPIC-LR16` at `25%` (`+10.19`, Holm $p = 0.014$; at `15%`, MC Holm $p = 0.062$ vs. exact $0.046$). Crucially, **neither `Q15` nor `Q25` significantly beats `HYPIC-Dense`** (MC Holm $p = 0.590, 0.332$; exact $0.570, 0.326$), `Q15` vs. `EntryProbe-GDN` is significant on `Agree-F1` (Holm $p = 0.002$) but not F1 (Holm $p = 0.108$), and **`2WikiMultihopQA` accounts for `58.7%` (`9B`) / `59.5%` (`4B`)** of `Q25`'s remaining pooled gap to `Full-Prefill`.

4. **Observed Eager H100 Runtime Behavior (`Exp3`, `N = 25` `HotpotQA` x `3` randomized repeats, `15.1k` hybrid / `15.0k` pure median tokens):**
   - Under eager HuggingFace `transformers` (`DynamicCache` + reference PyTorch GDN), even exact `Prefix-Only (d0)` runs slower than single-call `Full-Prefill` (`0.52x`, `0.70x`, `0.78x`).
   - On `9B`, `Exit-Overwrite+Seam` (`1.05x`, idealized $N^* \ge 34$) and `HYPIC-LR16` (`1.03x`, $N^* \ge 103$) both **regress p95 latency** (`538.1 -> 546.1 / 556.5 ms`) while losing `-16.7` / `-13.8` F1 on reconstructed `q_idx in [1, 25]` (`-16.2` / `-17.6` on full `N=60` `HotpotQA`); `QuerySelect-GDN` runs at `0.32x–0.71x` eager. We observed no matched-quality latency win among timed arms; architectural causes are framed as unverified hypotheses without CUDA kernel traces.

---

## 2. Pooled `LongBench` Summary (`N = 180` / Model, Unquantized `bfloat16`)

`Pool F1`, `Agree-F1` (token-overlap F1 vs. `Full-Prefill`, not exact match), and `Mean KL` are pooled directly from four-decimal JSONL rows (`N = 180`; full-precision rescoring leaves all 32 displayed pooled F1 and `Agree-F1` means unchanged). `GDN*` is the equal-weight macro-average of active logical GDN payload across splits: for `HYPIC` and page arms it omits first-passage exit state $S$ (see Paper Table 1 for fixed-$d_0$ and arbitrary-order like-for-like totals; token-weighted `9B` `HYPIC-LR16` is `12.03` vs. `13.54` macro-average, `HYPIC-Dense` is `39.34` vs. `44.18`), whereas `Exit-Overwrite` controls already include every passage's `24 MiB` `bf16` exit state $S$ + `Conv1d` (`22.80` macro mean).

| Model | Method | Hotpot F1 | 2Wiki F1 | MuSiQue F1 | Pool F1 | Agree-F1 | Mean KL | GDN* (MiB/1k) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B`** | `Full-Prefill` | `55.34` | `45.46` | `27.58` | `42.79` | `100.0%` | `0.000` | `0.00` |
| *(Pure, 140.625 MiB KV)* | `Wide Seam (15%)` | `49.17` | `33.79` | `22.49` | `35.15` | `65.3%` | `2.915` | `0.00` |
| | `QuerySelect-Page (15%)` | `44.02` | `22.03` | `26.06` | `30.70` | `45.6%` | `4.602` | `0.00` |
| **`Qwen3.5-4B`** | `Full-Prefill` | `67.43` | `57.34` | `44.34` | `56.37` | `100.0%` | `0.000` | `0.00` |
| *(Hybrid, 31.25 MiB KV)* | `Exit-Overwrite+Seam (32)` | `44.67` | `27.48` | `28.57` | `33.57` | `41.8%` | `1.846` | `22.80` |
| | `HYPIC-Dense (w=32)` | `57.06` | `38.70` | `33.28` | `43.02` | `52.4%` | `1.505` | `44.18` |
| | `HYPIC-LowRank16 (w=32)` | `54.37` | `39.15` | `32.66` | `42.06` | `51.8%` | `1.527` | `13.49` |
| | `QuerySelect-GDN (15%)` | `53.96` | `33.17` | `29.47` | `38.87` | `56.0%` | `1.358` | `66.77` |
| | `QuerySelect-GDN (25%)` | `59.54` | `32.07` | `35.06` | `42.22` | `61.0%` | `1.172` | `66.77` |
| **`Qwen3.5-9B`** | `Full-Prefill` | `65.05` | `67.34` | `44.21` | `58.87` | `100.0%` | `0.000` | `0.00` |
| *(Hybrid, 31.25 MiB KV)* | `Exit-Overwrite+Seam (32)` | `48.88` | `28.21` | `28.22` | `35.10` | `46.5%` | `1.913` | `22.80` |
| | `HYPIC-Dense (w=32)` | `48.71` | `38.65` | `31.96` | `39.77` | `49.5%` | `1.675` | `44.18` |
| | `HYPIC-LowRank16 (w=32)` | `47.44` | `31.98` | `27.11` | `35.51` | `48.4%` | `1.725` | `13.54` |
| | `EntryProbe-GDN (15%)` | `51.99` | `29.04` | `29.21` | `36.75` | `45.3%` | `1.610` | `66.95` |
| | `QuerySelect-GDN (15%)` | `58.00` | `43.58` | `31.24` | `44.27` | `59.2%` | `1.054` | `66.95` |
| | `QuerySelect-GDN (25%)` | `61.71` | `44.13` | `31.24` | `45.70` | `62.9%` | `0.929` | `66.95` |

---

## 3. Repository Layout & Separated Reproduction Paths

```text
lmf-kv/
├── src/lmf_kv/
│   ├── torch_engine.py   # Unquantized bf16 PyTorch engine (HYPIC, Exit-Overwrite, QuerySelect, EntryProbe, diagnostics)
│   ├── hybrid_ops.py     # Archival v1 Apple Silicon MLX RoPE & GDN subspace ops
│   ├── engine.py         # Archival v1 4-bit MLX engine
│   ├── page_pool.py      # Reference-counted 256-token copy-on-write KV page pool
│   └── acl.py            # Capability-scoped document & page-selection authorization (not evaluated for side channels)
├── tests/
│   ├── test_torch_engine.py  # 7 CPU PyTorch tests: production extraction, mixed thresholds, int8, low-rank, partial RoPE, storage, tiny-model paths
│   └── test_invariants.py    # 7 archival MLX unit tests (RoPE, GDN associativity, compression, ACL)
├── experiments/
│   ├── modal_lmf_kv_v2.py        # Authenticated Modal H100/H200 bf16 runner (--stage gate1|exp1|exp2|exp3)
│   ├── export_v2_macros.py       # Offline LaTeX macro generator (2,682 verified macros + exact sign-flip sensitivity)
│   ├── make_v2_figures.py        # Offline TrueType-only vector figure generator (blank PDF metadata)
│   ├── PREREG_V2_HYBRID_PIC.md   # Internal v2 analysis plan (explicit deviations documented in Paper Appendix C)
│   └── results/                  # 11 active bf16 v2 JSON/JSONL/manifest files + 5 archival v1 MLX logs
├── paper/                        # LaTeX source, v2_metrics.tex, vector figures, build_paper.sh
└── scripts/
    └── build_anonymous_supplement.sh  # Identity-scrubbed supplement builder (fail-closed Tectonic gate)
```

### A. Offline Table, Figure, and Paper Reproduction (No GPU or `torch` Required)
Requires `python>=3.12`, `numpy`, `matplotlib`, and `tectonic` on `PATH` (or `TECTONIC=/path/to/tectonic`):
```bash
python3 experiments/export_v2_macros.py
python3 experiments/make_v2_figures.py
./paper/build_paper.sh
```

### B. CPU PyTorch Unit Tests (`tests/test_torch_engine.py`)
Requires `torch>=2.6`, `transformers>=5.27`, and `pytest` (no GPU required):
```bash
PYTHONPATH=src pytest -v tests/test_torch_engine.py
```

### C. Legacy Apple Silicon MLX Unit Tests (`tests/test_invariants.py`)
Requires `mlx` and `mlx-lm` on Apple Silicon (with package installed or `PYTHONPATH=src`):
```bash
PYTHONPATH=src .venv/bin/pytest -v tests/test_invariants.py
```

### D. Authenticated Remote GPU Generation (Modal H100/H200, `bfloat16`)
Requires an authenticated `modal` CLI and HuggingFace access (`--stage` only; `N = 60`/split is hardcoded in `modal_lmf_kv_v2.py`). Note that `--stage exp2` writes per-query `*_rows.jsonl` logs to the remote Modal volume `lmf-kv-v2-vol`; download them into `experiments/results/` before re-running `export_v2_macros.py`:
```bash
modal run experiments/modal_lmf_kv_v2.py --stage gate1
modal run experiments/modal_lmf_kv_v2.py --stage exp1
modal run experiments/modal_lmf_kv_v2.py --stage exp2
modal volume get lmf-kv-v2-vol results/exp2_v2_Qwen3-4B-bf16_rows.jsonl experiments/results/
modal volume get lmf-kv-v2-vol results/exp2_v2_Qwen3.5-4B-bf16_rows.jsonl experiments/results/
modal volume get lmf-kv-v2-vol results/exp2_v2_Qwen3.5-9B-bf16_rows.jsonl experiments/results/
modal run experiments/modal_lmf_kv_v2.py --stage exp3
```
