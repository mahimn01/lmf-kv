# Frozen Experimental Protocol — LMF-KV Overhaul v2 (`PREREG_V2_HYBRID_PIC`)

**Frozen Date:** 2026-12-15 (disclosing earlier synthetic `PREREGISTRATION.md` / `exp2_hybrid_pareto.json` as superseded; LongBench v2 runs are prospectively specified below).
**Models:** `mlx-community/Qwen3.5-4B-4bit`, `mlx-community/Qwen3.5-9B-4bit` (3:1 GDN-attention hybrids), and `mlx-community/Qwen3-4B-4bit` (same-family pure-Transformer control on all three datasets).

## 1. Real-Weights Exactness Gate (Appendix / Reproducibility Check)
On 10 multi-passage contexts (`Qwen3.5-4B-4bit` and `Qwen3.5-9B-4bit`), assert:
- Single unrelocated passage compilation == `Full-Prefill` (`KL < 0.01`, `10/10` exact answer match);
- `refresh_ratio = 1.0` == `Full-Prefill` (`KL < 0.01`, `10/10` exact answer match);
- Layer-0 dense tail affine transport `(S_live(w) @ P_tail + U_tail)` after `w=8` seam == sequential Layer-0 state (`rel L2 < 1e-3`);
- Zero NaNs under int8 per-row quantization (`scale` floored at `1e-4` in fp16).

## 2. Experiment 1 v2 — Mechanistic Spectrum, Rank Sweep, Fixed-Selection KL & Within-Model Causal Split
1. **768-head (4B) & 768-head (9B) Operator Decay & Singular-Value Spectrum (fixing M3, M4):**
   - Measured over **200 distinct passages** (`2WikiMultihopQA` + `HotpotQA`) on **both** `Qwen3.5-4B-4bit` and `Qwen3.5-9B-4bit`, for both 256-token pages and full passages (after `w=8` seam):
   - Per-layer active-head fraction ($\|P_h\|_F / \sqrt{d_k} \ge \tau$ for $\tau \in \{10^{-3}, 10^{-2}, 5 \times 10^{-2}\}$);
   - Singular-value energy captured by trace-shifted residual $\Delta P_h = P_h - \gamma_h I$ across ranks $r \in \{4, 8, 16, 32\}$;
   - Compare trace scalar $\gamma_h = \mathrm{tr}(P_h)/d_k$ vs. exact diagonal mean / gate product.
2. **Strictly Fixed-Selection Compression KL & Rank Ablation (fixing M2, M4):**
   - On 40 contexts (`Qwen3.5-4B` & `9B`), compute `selected_pages` ONCE using the dense fp32 reference engine and pass `fixed_selected_pages` to EVERY compression mode (`dense_bf16`, `lowrank_r{4,8,16,32}_int8`, `scalar_int8`, `no_gdn_prop`), plus per-passage `hypic_dense` vs. `hypic_lowrank_r{8,16,32}` (measuring both KL vs. dense and KL vs. full prefill, and exact `state_nbytes` vs. `operator_nbytes`!).
3. **Within-Model Causal Attribution (`Causal-ResetGDN-Only` vs. `Causal-BlockAttn-Only`, fixing F3):**
   - Run on 50 contexts each of `HotpotQA`, `2WikiMultihopQA`, and `MuSiQue` on BOTH `Qwen3.5-4B-4bit` and `Qwen3.5-9B-4bit`, proving causally within the SAME model how much F1/KL loss comes from breaking GDN recurrence vs. breaking cross-passage attention.

## 3. Experiment 2 v2 — Faithful `HYPIC` vs. `LinearKV` vs. Mid-Passage Query-Driven Refresh
- **Datasets:** LongBench `HotpotQA` (`N=100`, HYPIC's own workload), `2WikiMultihopQA` (`N=100`), and `MuSiQue` (`N=100`) — saving **per-query JSONL rows** (`qid`, `dataset`, `gold`, `pred`, `f1`, `agree_full`, `kl`, `jsd`, `recomp_frac`, `selected_pages`) across 2 permutation seeds on `HotpotQA`/`2WikiMQA` (`N=100` each) and 1 seed on `MuSiQue` (`N=100`) — plus full `N=200` on primary `2WikiMQA` + `HotpotQA` if runtime allows.
- **Arms (Hybrids — `Qwen3.5-4B` & `9B`):**
  1. `Full-Prefill` (oracle)
  2. `Prefix-Only (d0 hit)` (Marconi-style exact prefix)
  3. `Zero-Refresh (LowRank16-int8)`
  4. `LinearKV (w=0)` (single cached passage exit state, zero operator bytes)
  5. `LinearKV + Seam (w=8)` & `LinearKV + Seam (w=32)`
  6. `Faithful HYPIC-Dense (w=8)` & `Faithful HYPIC-Dense (w=32)` (excluded seam -> live `S_live(w)` -> dense tail `(P_tail, U_tail)`)
  7. `Faithful HYPIC-LowRank16 (w=32)` (our per-passage compressed HYPIC: ~10–18 MiB/1k!)
  8. `CacheBlend-style Page + GDN (15%)` & `CacheBlend-style Page NoGDN (15%)`
  9. `QuerySelect-NoGDN (15%)`
  10. `QuerySelect-GDN (15%)` (and `25%` matched sweep on full `N=100` — fixing F3's `N=50` subset mismatch!)
- **Arms (Pure-Transformer Control — `Qwen3-4B-4bit` on ALL THREE datasets):**
  - `Full-Prefill`, `Prefix-Only (d0)`, `Zero-Refresh`, `EPIC-style Seam (w=8, 32)`, `CacheBlend-style Token (matched 15.5% budget)`, `CacheBlend-style Page (15%)`, `QuerySelect-Page (15%)`.
- **Statistics:** Paired bootstrap 95% CIs (`n_boot = 10,000`) + Holm-Bonferroni corrected two-sided paired permutation tests across focal contrasts.

## 4. Experiment 3 v2 — Isolated Timing & Compile Break-Even Benchmark (fixing M5)
- Executed ONLY when no competing GPU/MLX workloads are running, with symmetric pre-tokenized document storage in `PrefixBaselineEngine` and `LmfKvHybridEngine`, randomized arm order, 3 repeats per query (reporting median + p95 TTFT), offline document compile time, and exact reuse break-even $N^* = T_{\text{compile}} / (T_{\text{full}} - T_{\text{link}})$.
