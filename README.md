# Position-Independent Context Caching for Hybrid Recurrent-Attention Language Models (`lmf-kv`)

**Author:** Mahimn Patel (University of Toronto)  
**Working Paper:** [`paper/main_preprint.pdf`](paper/main_preprint.pdf)  
**Hardware & Stack:** Apple M5 Pro (`64 GB` unified memory), MLX `0.32.5`, evaluated on **`Qwen3-4B-4bit`** (closest available same-family 36-layer pure Transformer), **`Qwen3.5-4B-4bit`**, and **`Qwen3.5-9B-4bit`** (32-layer 3:1 `GatedDeltaNet` + RoPE full-attention hybrids) across the full, unfiltered `LongBench` **`2WikiMultihopQA` (`N = 200`)** and **`MuSiQue` (`N = 200`)** multi-hop QA splits.

---

## 1. Problem & Empirical Findings

Position-independent context (PIC) caching precomputes per-passage caches in isolation and links them in arbitrary retrieval orders so RAG and multi-file coding engines do not re-prefill passages when preceding context changes. Existing PIC methods (`CacheBlend`, `EPIC`, `FusionRAG`) target pure self-attention Transformers, whereas hybrid prefix caches (`Marconi`) require exact prefix matches from token zero.

Measuring modular PIC across **`Qwen3-4B-4bit`** (`2560` hidden width, `36` attention layers, `1024` KV dim/layer) and 3:1 `GatedDeltaNet`--RoPE hybrids (**`Qwen3.5-4B-4bit`** and **`Qwen3.5-9B-4bit`**, `24` GDN + `8` attention layers sharing identical KV and GDN state dimensions) yields three empirical findings:

![Within-Family Drift Comparison](figures/fig1_controlled_drift_and_spatial.png)

1. **Interior recurrent drift vs. Transformer sink concentration.**
   - Across 16 permuted `LongBench` `2WikiMultihopQA` multi-passage contexts (8 passages/context), relative $L_2$ key drift averaged over the deep half of the network ($\ge 50\%$ depth) is `1.9x` higher on `Qwen3.5-4B` (`57.8%`) and `Qwen3.5-9B` (`56.5%`) than on `Qwen3-4B` (`29.7%`), and drops to `11.5%` at `Qwen3-4B`'s final layer while remaining at `51.3%` and `50.7%` on `Qwen3.5`.
   - Inside relocated passages at `Layer 27`, `Qwen3-4B` drift halves from initial sink tokens (`49.5%`) to interior tokens (`24.3%–25.6%`), whereas `Qwen3.5-9B` stays above `56%` across all interior offsets.
   - Consequently, chunk-initial sink refresh (`EPIC-LegoLink`, leading `32` tokens/passage) recovers `81.6%` of full-prefill F1 on `Qwen3-4B` (`35.67` vs. `43.74`, paired `+6.51 [+0.65, +12.63]`), is indistinguishable from `Zero-Refresh` on `Qwen3.5-4B` (`+3.32 [-2.30, +8.89]` on `2WikiMultihopQA`; `+1.96 [-2.76, +6.68]` on `MuSiQue`), and leaves `34.7%–36.0%` of full-prefill F1 unrecovered on `Qwen3.5-9B`.

![Page-Scale Head Decay and Operator Storage](figures/fig2_gdn_compression_and_spectrum.png)

2. **Half of recurrent heads forget within one page; low-rank `int8` transport helps slow-decay heads.**
   - Within a single `GatedDeltaNet` layer under frozen projections (exact at Layer 0, linearized approximation for $\ell \ge 1$), unrolling a page yields $\mathcal{T}_p(S_{\mathrm{in}}) = S_{\mathrm{in}} P_p + U_p = \tilde{S}_p + (S_{\mathrm{in}} - \tilde{S}_{p-1}) P_p$, eliminating $U_p$.
   - Across `Qwen3.5`'s `24 x 32 = 768` value heads, `50.3%` of heads at `p = 256` (`55.9%` at `p = 512`) decay below $\|P_p\|_F/\sqrt{128} < 0.01$ within one page and require zero transport matrices.
   - Sketching rank-16 factors on active slow-decay heads via 2-step GPU Cholesky-QR subspace iteration (`13.9 ms/page`) with per-row `int8` quantization (**`LowRank16-int8`**) shrinks auxiliary GDN memory by `4.2x` at `p = 256` (`284.1 -> 67.7 MB / 1k tokens`) and `7.2x` at `p = 512` (`39.6 MB / 1k tokens`), staying within `0.056` mean (`0.009` median) first-token KL of dense transport.
   - Compared against pure `NoGDN` (static $\tilde{S}_p$ in both routing and linking), `LowRank16-int8` transport improves QA F1 across all 8 hybrid selector--dataset--model pairs (`+1.48` to `+8.28` F1; 95% paired bootstrap CIs exclude zero in 5 of 8 pairs, including all 4 `Qwen3.5-9B` pairs) at a cost of `10%–45%` higher linking latency and `63.5–68.8 MB / 1k tokens` (`2.0x–2.2x` KV).

![Full-Split LongBench Results and Refresh Sweeps](figures/fig3_longbench_accuracy_speedup_pareto.png)

3. **Selector equivalence, TTFT speedups, and larger hybrid interior refresh budgets.**
   - Across all four `N = 200` hybrid evaluations, `Layer-3` query-attention page selection (`QuerySelect-GDN`) and `CacheBlend-GDN` achieve statistically indistinguishable QA F1 (paired differences `-2.47` to `+0.99` F1), while `QuerySelect-GDN` runs `1.12x–1.37x` faster by routing from fast-forwarded `Layers 0..2` states instead of running early layers live across relocated passages.
   - At a `15%` refresh budget, `QuerySelect-GDN` yields `3.37x–4.71x` warm TTFT speedups over `Full-Prefill` (`3.03x–4.26x` over first-passage exact-prefix hits) at a `16.4%–21.0%` relative F1 loss (`-6.36` to `-11.28` F1 points).
   - On the matched 50-query refresh sweep (`r in [0%, 50%]`), `Qwen3-4B` reaches `92.1%` F1 recovery at `25%` recompute (`103.9%` at `50%`), whereas `Qwen3.5-4B` reaches `75.7%` (`81.6%` at `50%`) and `Qwen3.5-9B` climbs from `67.5%` (`15%`, `4.90x`) to `80.1%` (`25%`, `3.32x`), `89.3%` (`35%`, `2.55x`), and `96.2%` (`50%`, `1.91x`), with `p = 256` outperforming `p = 512` at every budget.

---

## 2. Full-Split `LongBench` Summary (`N = 200` per Dataset)

| Model & Dataset (`N = 200`) | Method | Refreshed Toks | QA F1 (`95%` CI) | Agree F1 | 1st-Tok KL (med) | Warm TTFT (ms) | vs. Full / vs. Prefix |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B`** (`2WikiMQA`, `7.5k`) | `Full-Prefill` | `100%` | `43.74 [37.4, 50.1]` | `100.0%` | `0.00 (0.00)` | `4,145.4` | `1.00x` / `0.89x` |
| *(Transformer, 36 attn, H=0.25)* | `Prefix-Only (d0 hit)` | `89.8%` | `43.74 [37.4, 50.1]` | `100.0%` | `0.00 (0.00)` | `3,689.3` | `1.12x` / `1.00x` |
| | `Zero-Refresh` | `0.0%` | `29.17 [23.5, 35.1]` | `41.8%` | `4.88 (2.74)` | `273.3` | `15.17x` / `13.50x` |
| | `EPIC-LegoLink (32 tok)` | `5.1%` | `35.67 [29.7, 41.9]` | `56.5%` | `3.46 (0.64)` | `900.9` | `4.60x` / `4.10x` |
| | `CacheBlend-Token (15%)` | `13.5%` | `36.70 [30.6, 43.0]` | `63.0%` | `2.53 (0.16)` | `1,086.1` | `3.82x` / `3.40x` |
| | `CacheBlend-Page (15%)` | `15.6%` | `34.01 [28.0, 40.2]` | `60.2%` | `2.94 (0.26)` | `1,287.8` | `3.22x` / `2.86x` |
| | `QuerySelect-Page (15%)` | `15.5%` | `34.82 [28.7, 41.0]` | `52.0%` | `4.03 (0.98)` | `1,316.1` | `3.15x` / `2.80x` |
| **`Qwen3.5-4B`** (`2WikiMQA`, `7.5k`) | `Full-Prefill` | `100%` | `53.70 [47.2, 60.2]` | `100.0%` | `0.00 (0.00)` | `3,561.1` | `1.00x` / `0.90x` |
| *(3:1 Hybrid, 24 GDN + 8 attn)* | `Prefix-Only (d0 hit)` | `89.8%` | `53.70 [47.2, 60.2]` | `100.0%` | `0.00 (0.00)` | `3,205.1` | `1.11x` / `1.00x` |
| | `Zero-Refresh (+GDN)` | `0.0%` | `31.59 [25.6, 37.8]` | `42.3%` | `1.99 (1.08)` | `338.0` | `10.54x` / `9.48x` |
| | `EPIC-LegoLink (32 tok)` | `5.1%` | `34.91 [28.6, 41.4]` | `47.9%` | `1.68 (0.86)` | `674.8` | `5.28x` / `4.75x` |
| | `CacheBlend-NoGDN (15%)` | `15.4%` | `39.66 [33.4, 46.2]` | `54.4%` | `1.55 (0.58)` | `1,090.8` | `3.26x` / `2.94x` |
| | `CacheBlend-GDN (15%)` | `15.4%` | `43.51 [37.2, 49.9]` | `58.8%` | `1.22 (0.31)` | `1,303.2` | `2.73x` / `2.46x` |
| | `QuerySelect-NoGDN (15%)` | `15.5%` | `35.77 [29.7, 42.1]` | `54.6%` | `1.60 (0.58)` | `793.1` | `4.49x` / `4.04x` |
| | `QuerySelect-GDN (15%)` | `15.5%` | `42.42 [36.0, 48.9]` | `61.7%` | `1.09 (0.32)` | `1,058.2` | `3.37x` / `3.03x` |
| **`Qwen3.5-9B`** (`2WikiMQA`, `7.5k`) | `Full-Prefill` | `100%` | `58.59 [52.2, 64.9]` | `100.0%` | `0.00 (0.00)` | `4,369.0` | `1.00x` / `0.91x` |
| *(3:1 Hybrid, 24 GDN + 8 attn)* | `Prefix-Only (d0 hit)` | `89.8%` | `58.59 [52.2, 64.9]` | `100.0%` | `0.00 (0.00)` | `3,956.4` | `1.10x` / `1.00x` |
| | `Zero-Refresh (+GDN)` | `0.0%` | `29.98 [24.1, 36.2]` | `42.6%` | `2.16 (1.04)` | `200.6` | `21.78x` / `19.73x` |
| | `EPIC-LegoLink (32 tok)` | `5.1%` | `37.47 [31.0, 43.9]` | `50.2%` | `1.72 (0.66)` | `487.3` | `8.97x` / `8.12x` |
| | `CacheBlend-NoGDN (15%)` | `15.4%` | `42.14 [35.7, 48.6]` | `52.1%` | `1.64 (0.50)` | `1,156.3` | `3.78x` / `3.42x` |
| | `CacheBlend-GDN (15%)` | `15.4%` | `50.42 [43.9, 57.0]` | `64.3%` | `1.29 (0.21)` | `1,269.6` | `3.44x` / `3.12x` |
| | `QuerySelect-NoGDN (15%)` | `15.5%` | `42.29 [35.9, 48.9]` | `55.4%` | `1.52 (0.40)` | `785.9` | `5.56x` / `5.03x` |
| | `QuerySelect-GDN (15%)` | `15.6%` | `47.95 [41.5, 54.4]` | `66.0%` | `1.22 (0.20)` | `927.7` | `4.71x` / `4.26x` |
| **`Qwen3.5-4B`** (`MuSiQue`, `16.3k`) | `Full-Prefill` | `100%` | `39.15 [33.2, 45.5]` | `100.0%` | `0.00 (0.00)` | `7,696.0` | `1.00x` / `0.92x` |
| | `Prefix-Only (d0 hit)` | `90.5%` | `39.15 [33.2, 45.5]` | `100.0%` | `0.00 (0.00)` | `7,099.2` | `1.08x` / `1.00x` |
| | `Zero-Refresh (+GDN)` | `0.0%` | `24.62 [19.4, 30.1]` | `28.6%` | `2.49 (1.61)` | `567.0` | `13.57x` / `12.52x` |
| | `EPIC-LegoLink (32 tok)` | `2.1%` | `26.58 [21.0, 32.3]` | `34.4%` | `2.28 (1.17)` | `963.0` | `7.99x` / `7.37x` |
| | `CacheBlend-NoGDN (15%)` | `14.3%` | `29.96 [24.2, 36.0]` | `49.9%` | `1.62 (0.77)` | `2,134.7` | `3.61x` / `3.33x` |
| | `CacheBlend-GDN (15%)` | `14.3%` | `31.80 [25.9, 38.1]` | `54.2%` | `1.32 (0.50)` | `2,510.3` | `3.07x` / `2.83x` |
| | `QuerySelect-NoGDN (15%)` | `14.3%` | `31.31 [25.5, 37.3]` | `50.6%` | `1.54 (0.63)` | `1,553.7` | `4.95x` / `4.57x` |
| | `QuerySelect-GDN (15%)` | `14.4%` | `32.80 [26.7, 39.0]` | `55.1%` | `1.24 (0.43)` | `2,115.1` | `3.64x` / `3.36x` |
| **`Qwen3.5-9B`** (`MuSiQue`, `16.3k`) | `Full-Prefill` | `100%` | `45.95 [39.7, 52.3]` | `100.0%` | `0.00 (0.00)` | `11,548.0` | `1.00x` / `0.91x` |
| | `Prefix-Only (d0 hit)` | `90.5%` | `45.95 [39.7, 52.3]` | `100.0%` | `0.00 (0.00)` | `10,550.7` | `1.09x` / `1.00x` |
| | `Zero-Refresh (+GDN)` | `0.0%` | `25.30 [20.0, 31.0]` | `39.6%` | `2.20 (1.43)` | `639.8` | `18.05x` / `16.49x` |
| | `EPIC-LegoLink (32 tok)` | `2.1%` | `30.02 [24.2, 35.9]` | `44.8%` | `2.10 (1.08)` | `1,188.2` | `9.72x` / `8.88x` |
| | `CacheBlend-NoGDN (15%)` | `14.3%` | `32.68 [26.7, 38.8]` | `55.5%` | `1.47 (0.53)` | `3,119.3` | `3.70x` / `3.38x` |
| | `CacheBlend-GDN (15%)` | `14.3%` | `38.37 [32.3, 44.7]` | `58.8%` | `1.11 (0.38)` | `3,609.6` | `3.20x` / `2.92x` |
| | `QuerySelect-NoGDN (15%)` | `14.4%` | `33.90 [27.8, 40.0]` | `53.1%` | `1.53 (0.68)` | `2,217.6` | `5.21x` / `4.76x` |
| | `QuerySelect-GDN (15%)` | `14.4%` | `38.42 [32.2, 44.7]` | `62.2%` | `1.14 (0.36)` | `3,216.3` | `3.59x` / `3.28x` |

---

## 3. Repository Layout & Reproduction

```text
lmf-kv/
├── src/lmf_kv/
│   ├── hybrid_ops.py   # RoPE key relocation & GPU subspace LowRank16-int8 / dense GDN transport
│   ├── engine.py       # Pre-allocated in-place hybrid & pure-Transformer PIC engine + CacheBlend/EPIC arms
│   ├── page_pool.py    # Reference-counted 256-token copy-on-write KV page pool
│   └── acl.py          # Capability-scoped document & page-selection-keyed tuple authorization
├── tests/
│   └── test_invariants.py  # Unit tests for RoPE shifts, GDN associativity, compression, pure-Transformer & hybrid arms
├── experiments/
│   ├── exp_hybrid_pic_mechanisms.py   # Exp 1: Qwen3-4B vs Qwen3.5-4B/9B drift & unified-prompt GDN compression
│   ├── exp_longbench_hybrid_pic.py    # Exp 2: Full-split LongBench 2WikiMultihopQA (N=200) & MuSiQue (N=200) + sweeps
│   ├── make_figures.py                # Generates Fig 1, Fig 2, and Fig 3
│   └── results/                       # JSON benchmark outputs
├── figures/                           # Vector PDF and 300-DPI PNG figures
└── paper/                             # LaTeX source & working paper (main_preprint.pdf, main_anonymous.pdf)
```

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[dev]"
.venv/bin/pytest -v
HF_HUB_DISABLE_XET=1 .venv/bin/python experiments/exp_hybrid_pic_mechanisms.py
HF_HUB_DISABLE_XET=1 .venv/bin/python experiments/exp_longbench_hybrid_pic.py --n-2wiki 200 --n-musique 200
./paper/build_paper.sh
```
