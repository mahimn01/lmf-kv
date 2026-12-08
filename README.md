# Position-Independent Context Caching for Hybrid Recurrent-Attention Language Models (`lmf-kv`)

**Author:** Mahimn Patel (University of Toronto)  
**Working Paper:** [`paper/main_preprint.pdf`](paper/main_preprint.pdf)  
**Hardware & Stack:** Apple M5 Pro (`64 GB` unified memory), MLX `0.32.5`, evaluated on **`Qwen3-4B-4bit`** (36-layer pure-Transformer control), **`Qwen3.5-4B-4bit`**, and **`Qwen3.5-9B-4bit`** (32-layer 3:1 `GatedDeltaNet` + RoPE full-attention hybrids) across public `LongBench` multi-hop QA (**`2WikiMultihopQA`** and **`MuSiQue`**).

---

## 1. Problem & Core Findings

Position-independent context (PIC) caching precomputes per-passage caches in isolation and links them in arbitrary retrieval orders so RAG and multi-file coding engines do not re-prefill passages when preceding context changes. Existing PIC methods (`CacheBlend`, `EPIC`, `FusionRAG`) target pure self-attention Transformers, whereas hybrid prefix caches (`Marconi`) require exact prefix matches from token zero.

Comparing **`Qwen3-4B-4bit`** (pure GQA Transformer, `2560` hidden width, `1024` KV dim/layer) against matched 3:1 `GatedDeltaNet`--RoPE hybrids (**`Qwen3.5-4B-4bit`** and **`Qwen3.5-9B-4bit`**, which share identical 32-layer KV and `GatedDeltaNet` tensor dimensions and differ only in `2560` vs. `4096` hidden width) shows three practical results:

![Controlled Within-Family Drift](figures/fig1_controlled_drift_and_spatial.png)

1. **Pure Transformers self-correct relocated key drift; 3:1 hybrids do not.**
   - Across permuted `LongBench` `2WikiMultihopQA` passages, pure-Transformer `Qwen3-4B` key drift peaks at `43.5%` mid-network (`58%` depth) and drops back to **`11.9%`** at the final layer, concentrating in the leading 16-token sink window (`48.8%` vs. `24.5%` interior).
   - On `Qwen3.5-4B` and `Qwen3.5-9B`, interleaved `GatedDeltaNet` readouts $y_t = S_t q_t$ propagate missing prefix context across *all* interior tokens, keeping final-layer key drift at **`46.5%–46.7%` (`3.9x` higher)** and interior deep-layer drift above `52%`.
   - As a result, **`EPIC` boundary refresh (`16+16` tokens) recovers `86.2%` of full-prefill F1 on pure-Transformer `Qwen3-4B` (`31.64` vs. `36.70`), but stalls near zero-refresh on both hybrids (`28.70` vs. `27.90` on `4B`; `36.00` vs. `34.40` on `9B`)**.

![Multi-Scale Decay Sparsity and Operator Compression](figures/fig2_gdn_compression_and_spectrum.png)

2. **Decay-pruned low-rank `int8` transport cuts recurrent page storage by `4.3x–7.2x`.**
   - Within a single `GatedDeltaNet` layer under frozen projections (exact at Layer 0, linearized approximation for $\ell \ge 1$), unrolling a page yields $\mathcal{T}_p(S_{\mathrm{in}}) = S_{\mathrm{in}} P_p + U_p = \tilde{S}_p + (S_{\mathrm{in}} - \tilde{S}_{p-1}) P_p$, eliminating $U_p$.
   - Across `Qwen3.5`'s `24 x 32 = 768` value heads, **`51.5%` (`p=256`) to `57.2%` (`p=512`) of heads decay below $\|P_p\|_F/\sqrt{128} < 0.01$ within one page** and need zero transport storage.
   - Quantizing $\tilde{S}_p$ to per-row `int8` and storing scalar trace decay $\gamma_h I$ plus rank-16 `int8` SVD factors of $P_h - \gamma_h I$ only on active heads (**`LowRank16-int8`**) reduces auxiliary GDN storage from `300.5 MB / 1k tokens` (`9.62x` KV) down to **`69.2 MB / 1k tokens` (`p=256`, `4.3x` smaller)** and **`41.8 MB / 1k tokens` (`p=512`, `7.2x` smaller)** without hurting first-token KL (`0.0558` vs. `0.0641` dense; dropping the rank-16 off-diagonal term in `Scalar-int8` degrades KL to `0.1489–0.1757`).

![LongBench Multi-Hop QA Results and Sweeps](figures/fig3_longbench_accuracy_speedup_pareto.png)

3. **`Layer-3` query routing + pre-allocated in-place KV linking gives `3.4x–4.4x` warm TTFT speedups—with clear trade-offs and boundaries.**
   - Using `Layer 3` (`12.5%` depth, `19%` mean key drift) to score relocated pages against the question without running early layers live over all relocated document tokens, and assembling selected + shifted KV slices into one pre-allocated `KVCache` buffer:
     - **`2WikiMultihopQA` (`N=50`, `6.2k` tokens/query):** `Ours (15%)` reaches `41.31` F1 on `Qwen3.5-4B` (`3.45x` vs. `Full-Prefill`, `2.98x` vs. `Marconi` `Prefix-Only`) and `43.37` F1 on `Qwen3.5-9B` (`65.9%` Full-Prefill Agreement F1, `3.72x` vs. `Full-Prefill`, `3.40x` vs. `Prefix-Only`), beating `CacheBlend-GDN` by `+5.4` to `+6.0` F1 points at `1.23x–1.34x` lower latency.
     - **`MuSiQue` (`N=30`, `15.9k` tokens/query):** On `Qwen3.5-9B`, adding `LowRank16-int8` GDN transport lifts `QuerySelect` from `30.76` to `37.43` F1 (`+6.7` points, `4.42x` vs. `Full-Prefill`, `3.92x` vs. `Prefix-Only`) and lifts `CacheBlend` from `30.14` to `41.07` F1 (`+10.9` points, `3.33x` speedup).
   - **Honest boundaries:** Whereas `15%` refresh recovers `99.9%` of full-prefill F1 on pure-Transformer `Qwen3-4B` (`36.65` vs. `36.70`), hybrids recover `68%–81%` at `15%` refresh and climb to `88%` recovery at `35%` refresh (`54.4%` F1 on the 25-query `9B` sweep at `2.16x` speedup). On 15.9k-token `MuSiQue`, single-layer `Layer-3` question routing can miss unnamed Hop-2 bridge entities (`37.43` vs. `41.07` for `CacheBlend-GDN` on `9B`, and `22.2–25.7` across `15%` arms on `4B`).

---

## 2. Summary Table (`LongBench` Multi-Hop QA)

| Model & Dataset | Method | Refreshed Toks | QA F1 (`95%` CI) | Agree F1 | 1st-Tok KL (med) | Warm TTFT (ms) | vs. Full / vs. Prefix |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B`** (`2WikiMQA`, `6.1k`) | `Full-Prefill` | `100%` | `36.70 [24.2, 49.6]` | `100.0%` | `0.00 (0.00)` | `3,034.7` | `1.00x` / `0.92x` |
| *(Pure Transformer, 36 attn)* | `Zero-Refresh` | `0.0%` | `17.06 [8.0, 27.3]` | `35.0%` | `6.71 (5.13)` | `216.9` | `13.99x` / `12.87x` |
| | `EPIC-Boundary (16+16)` | `5.8%` | `31.64 [20.2, 43.4]` | `52.1%` | `4.92 (2.00)` | `959.9` | `3.16x` / `2.91x` |
| | `CacheBlend (15%)` | `15.4%` | `30.94 [20.1, 42.5]` | `53.1%` | `4.39 (1.31)` | `896.8` | `3.38x` / `3.11x` |
| | `QuerySelect (15%)` | `16.1%` | `36.65 [24.7, 49.0]` | `54.4%` | `4.24 (1.31)` | `819.3` | `3.70x` / `3.41x` |
| **`Qwen3.5-4B`** (`2WikiMQA`, `6.2k`) | `Full-Prefill` | `100%` | `50.78 [37.6, 63.5]` | `100.0%` | `0.00 (0.00)` | `3,391.4` | `1.00x` / `0.87x` |
| *(3:1 Hybrid, 24 GDN + 8 attn)* | `Prefix-Only (Marconi d0)` | `90.9%` | `49.93 [37.0, 62.5]` | `97.9%` | `0.00 (0.00)` | `2,933.9` | `1.16x` / `1.00x` |
| | `Zero-Refresh (+GDN)` | `0.0%` | `27.90 [16.4, 40.3]` | `45.9%` | `2.14 (1.07)` | `352.2` | `9.63x` / `8.33x` |
| | `EPIC-Boundary (16+16)` | `5.8%` | `28.70 [17.1, 40.8]` | `46.9%` | `1.69 (0.70)` | `912.5` | `3.72x` / `3.22x` |
| | `CacheBlend-GDN (15%)` | `15.6%` | `35.29 [23.3, 47.6]` | `61.0%` | `1.20 (0.28)` | `1,206.0` | `2.81x` / `2.43x` |
| | `QuerySelect-NoGDN (15%)` | `16.0%` | `40.04 [27.8, 52.7]` | `55.5%` | `0.85 (0.37)` | `812.1` | `4.18x` / `3.61x` |
| | **`Ours (LowRank16, 15%)`** | `16.0%` | `41.31 [28.7, 54.2]` | `59.0%` | `0.74 (0.25)` | `983.1` | `3.45x` / `2.98x` |
| **`Qwen3.5-9B`** (`2WikiMQA`, `6.2k`) | `Full-Prefill` | `100%` | `63.63 [50.8, 75.9]` | `100.0%` | `0.00 (0.00)` | `4,711.9` | `1.00x` / `0.91x` |
| *(3:1 Hybrid, 24 GDN + 8 attn)* | `Prefix-Only (Marconi d0)` | `90.9%` | `65.63 [52.9, 77.5]` | `98.0%` | `0.00 (0.00)` | `4,300.5` | `1.10x` / `1.00x` |
| | `Zero-Refresh (+GDN)` | `0.0%` | `34.40 [22.0, 47.2]` | `43.0%` | `2.24 (1.20)` | `408.8` | `11.53x` / `10.52x` |
| | `EPIC-Boundary (16+16)` | `5.8%` | `36.00 [23.2, 48.8]` | `48.7%` | `1.77 (1.16)` | `1,133.7` | `4.16x` / `3.79x` |
| | `CacheBlend-GDN (15%)` | `15.5%` | `37.97 [25.2, 51.2]` | `57.1%` | `1.18 (0.21)` | `1,702.5` | `2.77x` / `2.53x` |
| | `QuerySelect-NoGDN (15%)` | `16.3%` | `43.17 [30.1, 56.3]` | `61.9%` | `1.31 (0.29)` | `1,093.6` | `4.31x` / `3.93x` |
| | **`Ours (LowRank16, 15%)`** | `16.3%` | `43.37 [30.3, 56.6]` | `65.9%` | `1.09 (0.21)` | `1,266.0` | `3.72x` / `3.40x` |
| **`Qwen3.5-9B`** (`MuSiQue`, `15.9k`) | `Full-Prefill` | `100%` | `59.55 [43.6, 74.3]` | `100.0%` | `0.00 (0.00)` | `12,905.9` | `1.00x` / `0.89x` |
| | `Prefix-Only (Marconi d0)` | `87.7%` | `58.89 [42.7, 73.8]` | `96.7%` | `0.00 (0.00)` | `11,442.4` | `1.13x` / `1.00x` |
| | `Zero-Refresh (+GDN)` | `0.0%` | `25.78 [12.6, 40.1]` | `24.6%` | `3.25 (1.98)` | `696.5` | `18.53x` / `16.43x` |
| | `EPIC-Boundary (16+16)` | `2.5%` | `19.67 [7.7, 33.2]` | `18.2%` | `3.25 (1.97)` | `1,561.9` | `8.26x` / `7.33x` |
| | `CacheBlend-NoGDN (15%)` | `14.0%` | `30.14 [16.2, 45.1]` | `35.4%` | `2.34 (0.97)` | `3,345.6` | `3.86x` / `3.42x` |
| | `CacheBlend-GDN (15%)` | `14.0%` | `41.07 [24.7, 57.7]` | `46.7%` | `1.34 (0.54)` | `3,876.1` | `3.33x` / `2.95x` |
| | `QuerySelect-NoGDN (15%)` | `13.9%` | `30.76 [16.3, 46.4]` | `36.4%` | `1.81 (0.59)` | `2,627.7` | `4.91x` / `4.35x` |
| | **`Ours (LowRank16, 15%)`** | `13.9%` | `37.43 [21.7, 53.7]` | `41.4%` | `1.42 (0.44)` | `2,919.0` | `4.42x` / `3.92x` |

---

## 3. Repository Layout & Reproduction

```text
lmf-kv/
├── src/lmf_kv/
│   ├── hybrid_ops.py   # RoPE key relocation & LowRank16-int8 / dense GatedDeltaNet page transport
│   ├── engine.py       # Pre-allocated in-place hybrid & pure-Transformer PIC engine + CacheBlend/EPIC arms
│   ├── page_pool.py    # Reference-counted 256-token copy-on-write KV page pool
│   └── acl.py          # Capability-scoped document & page-selection-keyed tuple authorization
├── tests/
│   └── test_invariants.py  # Unit tests for RoPE shifts, GDN associativity, compression, pure-Transformer & hybrid arms
├── experiments/
│   ├── exp_hybrid_pic_mechanisms.py   # Exp 1: Controlled Qwen3-4B vs Qwen3.5-4B/9B drift & GDN compression
│   ├── exp_longbench_hybrid_pic.py    # Exp 2: Public LongBench 2WikiMultihopQA & MuSiQue + Pareto sweeps
│   ├── make_figures.py                # Generates Fig 1, Fig 2, and Fig 3
│   └── results/                       # JSON benchmark outputs
├── figures/                           # Vector PDF and 300-DPI PNG figures
└── paper/                             # LaTeX source & working paper (main_preprint.pdf)
```

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[dev]"
.venv/bin/pytest -v
HF_HUB_DISABLE_XET=1 .venv/bin/python experiments/exp_hybrid_pic_mechanisms.py
HF_HUB_DISABLE_XET=1 .venv/bin/python experiments/exp_longbench_hybrid_pic.py --n-2wiki 50 --n-musique 30
./paper/build_paper.sh
```
