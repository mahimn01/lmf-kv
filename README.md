# Position-Independent Context Caching for Hybrid Recurrent-Attention Language Models (`lmf-kv`)

**Author:** Mahimn Patel (University of Toronto)  
**Working Paper:** [`paper/main_preprint.pdf`](paper/main_preprint.pdf)  
**Hardware & Stack:** Unquantized `bfloat16` PyTorch (`torch>=2.6`, `transformers>=5.27`, SDPA) on NVIDIA H100 80GB HBM3 (`Exp1` auto-scheduled on NVIDIA H200 in identical `bfloat16`), evaluated across **`Qwen/Qwen3.5-4B`**, **`Qwen/Qwen3.5-9B`** (32-layer 3:1 `GatedDeltaNet`--RoPE hybrids), and **`Qwen/Qwen3-4B`** (same-family 36-layer pure Transformer control) on `LongBench` **`HotpotQA`**, **`2WikiMultihopQA`**, and **`MuSiQue`** (`N = 60` per split, `180` queries/model, `540` end-to-end queries; plus `300` within-model causal-split queries and `200`-passage spectral profiling).

---

## 1. Key Findings (Unquantized `bfloat16`)

1. **Within-Model Causal Attribution (`Exp1`, `N = 50 x 3` datasets x `2` hybrids = `300` queries):**
   - Breaking cross-passage `GatedDeltaNet` (GDN) continuity alone (`Causal-ResetGDN-Only`, exact full attention preserved) loses **`-15.64` to `-20.67` F1** on `Qwen3.5-4B` and **`-9.25` to `-25.04` F1** on `Qwen3.5-9B`.
   - Breaking cross-passage full attention alone (`Causal-BlockAttn-Only`, exact unbroken GDN preserved) loses **`-15.24` to `-24.13` F1** on `Qwen3.5-4B` and **`-14.26` to `-30.43` F1** on `Qwen3.5-9B`.
   - Both cross-passage GDN continuity and cross-passage full attention are individually necessary.

2. **768-Head Operator Decay Spectrum & Separated State-vs.-Operator Compression (`Exp1`, `200` passages / `531` pages, `N = 40` fixed-selection):**
   - **`50.1%–51.3%`** of all 768 GDN heads at 256-token pages (**`54.6%–56.4%`** at passage tails) decay below `||P_h||_F / sqrt(128) < 0.01` and prune to **0 bytes**.
   - Scalar trace shift removes **`95.0%–95.1%`** (page) / **`91.7%–91.8%`** (tail) of active Frobenius energy; rank-16 SVD captures **`86.3%–86.5%`** (page) / **`79.4%–79.9%`** (tail) of the residual.
   - Deterministic 2-step GPU Cholesky-QR + per-row `int8` quantization (`LowRank16-int8`) compresses passage-level `HYPIC` operators **`15.9x–16.5x`** (`32.20 -> 1.95–2.03 MiB/1k` on `2WikiMQA`; **`9.36–10.22 MiB/1k` total GDN** on longer `HotpotQA`/`MuSiQue` passages — `< 33%` of `Qwen3.5`'s `31.25 MiB/1k` KV cache) at `0.0525–0.0560` mean `KL_ref` vs. `0.1357–0.2004` for `LinearKV`.
   - Separating state (`U` / `Conv1d`) from operator (`P`) storage exposes that **`89%`** of page-level GDN storage (`62.73 / 70.49 MiB/1k`) is per-page exit state $U_p$, not the compressed propagator $P_p$ (`7.56–7.76 MiB/1k`).

3. **End-to-End Multi-Hop QA (`Exp2`, `N = 60` x `3` datasets = `180` queries/model = `540` queries in `bfloat16`):**
   - **Pure-Transformer `Qwen3-4B`:** Wide chunk-initial seam refresh (`EPIC-style Wide Seam 15%`) leads (`35.15%` pooled F1, cutting KL `-1.687` nats and raising `Agree-F1 +19.7` pts vs. `QuerySelect-Page 15%`).
   - **Hybrid `Qwen3.5-4B`:** Passage-level affine transport (`HYPIC-Dense` `43.01%`, `HYPIC-LowRank16` `42.06%`) beats `LinearKV + Seam (w=32)` (`33.57%`) by **`+9.44`** and **`+8.49` F1** (Holm $p = 0.001, 0.004$) with no significant compression loss (`-0.96` F1, Holm $p = 1.000$).
   - **Hybrid `Qwen3.5-9B`:** Zero-prefill `Layer-3` query-guided interior refresh (`QuerySelect-GDN`) leads across pooled `N = 180`: at `15%` refresh (`44.27%` F1, `59.2%` Agree, KL `1.054`), it beats `LinearKV + Seam` by **`+9.17` F1** (Holm $p = 0.042$, KL `-0.859`), `HYPIC-LowRank16` by **`+8.76` F1** (raw $p = 0.008$, Holm $p = 0.062$, KL `-0.671`), and `CacheBlend-style GDN` by **`+7.53` F1** (raw $p = 0.015$, Agree `+13.9`, Holm $p = 0.002$). At `25%` refresh (`45.69%` pooled F1; **`61.71%` = `94.9%` of Full-Prefill on `HotpotQA`**), it beats both `LinearKV + Seam` (`+10.59` F1, Holm $p = 0.011$) and `HYPIC-LowRank16` (`+10.19` F1, Holm $p = 0.014$).
   - **Honest Limits:** `Qwen3.5-9B` shows scale sensitivity to passage-tail rank-16 compression (`-4.26` F1 vs. `HYPIC-Dense`, raw $p = 0.035$); unselected-page transport gives modest F1 lift once query-guided interior refresh is active (`QuerySelect-GDN` vs. `NoGDN`); and on `16k`-token `MuSiQue`, all single-pass PIC methods remain `9.3–13.0` F1 below `Full-Prefill` due to unnamed second-hop bridge entities.

4. **Isolated Dedicated-H100 Timing Diagnosis (`Exp3`, `N = 25` HotpotQA queries x `3` randomized repeats, `15.1k` median tokens):**
   - Under eager HuggingFace `transformers` (`DynamicCache` + reference PyTorch GDN), passing any cached prefix triggers 4D masked-SDPA fallback—slowing even exact `Prefix-Only (d0)` to **`0.52x–0.78x`** of fused `Full-Prefill` (`321–469 ms`).
   - Compressed `HYPIC-LowRank16 (w=32)` adds only **`+2.3 ms` (`+0.5%`) on 4B** and **`+6.1 ms` (`+1.4%`) on 9B** over `LinearKV + Seam (w=32)` (both crossing `>1.0x` on `9B`: `1.03x` / `1.05x`, break-even `N* = 102.1` / `33.6`), whereas multi-span `QuerySelect-GDN` (`0.49x–0.71x` eager) exposes the concrete serving-runtime requirements (paged KV buffers, prefix-aware FlashAttention, fused `flash-linear-attention` kernels) needed for datacenter H100 speedups.

---

## 2. Pooled `LongBench` Summary (`N = 180` / Model, Unquantized `bfloat16`)

| Model | Method | Hotpot F1 | 2Wiki F1 | MuSiQue F1 | Pool F1 | Agree F1 | Mean KL | GDN (MiB/1k) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B`** | `Full-Prefill` | `55.34` | `45.46` | `27.58` | `42.79` | `100.0%` | `0.000` | `0.00` |
| *(Pure, 140.6 MiB KV)* | `EPIC-Wide (15%)` | `49.17` | `33.79` | `22.49` | `35.15` | `65.3%` | `2.915` | `0.00` |
| | `QuerySelect-Page (15%)` | `44.02` | `22.03` | `26.06` | `30.70` | `45.6%` | `4.602` | `0.00` |
| **`Qwen3.5-4B`** | `Full-Prefill` | `67.43` | `57.34` | `44.34` | `56.37` | `100.0%` | `0.000` | `0.00` |
| *(Hybrid, 31.25 MiB KV)* | `LinearKV + Seam (w=32)` | `44.67` | `27.48` | `28.57` | `33.57` | `41.8%` | `1.846` | `22.80` |
| | `HYPIC-Dense (w=32)` | `57.06` | `38.70` | `33.28` | `43.01` | `52.4%` | `1.505` | `44.18` |
| | `HYPIC-LowRank16 (w=32)` | `54.37` | `39.15` | `32.66` | `42.06` | `51.8%` | `1.527` | `13.49` |
| | `QuerySelect-GDN (15%)` | `53.96` | `33.17` | `29.47` | `38.87` | `56.0%` | `1.358` | `66.77` |
| | `QuerySelect-GDN (25%)` | `59.54` | `32.07` | `35.06` | `42.22` | `61.0%` | `1.172` | `66.77` |
| **`Qwen3.5-9B`** | `Full-Prefill` | `65.05` | `67.34` | `44.21` | `58.87` | `100.0%` | `0.000` | `0.00` |
| *(Hybrid, 31.25 MiB KV)* | `LinearKV + Seam (w=32)` | `48.88` | `28.21` | `28.22` | `35.10` | `46.5%` | `1.913` | `22.80` |
| | `HYPIC-Dense (w=32)` | `48.71` | `38.65` | `31.96` | `39.77` | `49.5%` | `1.675` | `44.18` |
| | `HYPIC-LowRank16 (w=32)` | `47.44` | `31.98` | `27.11` | `35.51` | `48.4%` | `1.725` | `13.54` |
| | `CacheBlend-GDN (15%)` | `51.99` | `29.04` | `29.21` | `36.75` | `45.3%` | `1.610` | `66.95` |
| | `QuerySelect-GDN (15%)` | `58.00` | `43.58` | `31.24` | `44.27` | `59.2%` | `1.054` | `66.95` |
| | `QuerySelect-GDN (25%)` | `61.71` | `44.13` | `31.24` | `45.69` | `62.9%` | `0.929` | `66.95` |

---

## 3. Repository Layout & Reproduction

```text
lmf-kv/
├── src/lmf_kv/
│   ├── torch_engine.py  # Unquantized bf16 CUDA engine: HYPIC, LinearKV, QuerySelect, CacheBlend, causal splits
│   ├── hybrid_ops.py    # MLX RoPE key relocation & GPU subspace LowRank16-int8 GDN transport (legacy v1)
│   ├── engine.py        # MLX PIC engine (legacy 4-bit Apple Silicon v1)
│   ├── page_pool.py     # Reference-counted 256-token copy-on-write KV page pool
│   └── acl.py           # Capability-scoped document & page-selection-keyed tuple authorization
├── tests/
│   └── test_invariants.py  # 7 unit tests for RoPE shifts, GDN associativity, compression, and ACL invariants
├── experiments/
│   ├── modal_lmf_kv_v2.py        # Unquantized bf16 H100/H200 runner (Gate #1, Exp1, Exp2, Exp3)
│   ├── export_v2_macros.py       # Auto-exports verified LaTeX macros from primary JSON/JSONL logs
│   ├── make_v2_figures.py        # Generates TrueType-only Fig 1, Fig 2, and Fig 3 (zero Type-3 fonts)
│   ├── PREREG_V2_HYBRID_PIC.md   # Frozen v2 protocol (deviations documented in Paper Appendix C)
│   └── results/                  # Primary v2 JSON/JSONL logs + retained legacy v1 4-bit MLX logs
├── paper/                        # LaTeX source, v2_metrics.tex, vector figures, preprint & anonymous PDFs
└── scripts/
    └── build_anonymous_supplement.sh  # Identity-scrubbed supplement builder with Tectonic compile gate
```

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[dev]"
.venv/bin/pytest -v
modal run experiments/modal_lmf_kv_v2.py --stage exp1
modal run experiments/modal_lmf_kv_v2.py --stage exp2 --n-per-ds 60
modal run experiments/modal_lmf_kv_v2.py --stage exp3
./paper/build_paper.sh
./scripts/build_anonymous_supplement.sh
```
