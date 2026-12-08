# Pre-Registration: Permission-Factored Paged KV & Affine Recurrent State Composition (`LMF-KV`)

**Frozen Before Benchmark Execution:** `2026-12-07`  
**Author:** Mahimn Patel  
**Hardware Target:** Apple M5 Pro (`64 GB` unified memory), MLX `0.32.5`  
**Models:** `mlx-community/Qwen3.5-4B-4bit` and `mlx-community/Qwen3.5-9B-4bit` (32 layers: 8 full-attention RoPE layers at indices `3, 7, 11, 15, 19, 23, 27, 31` + 24 `GatedDeltaNet` recurrent layers)  
**Master Random Seed:** `20261207`

---

## 1. Hypotheses & Falsification Thresholds

### H1 — Zero Cross-ACL Timing Oracle & Bounded-Epoch Revocation Without Per-Principal Cache Fragmentation
- **Claim:** Addressing shared `256`-token physical KV/state pages by capability $\kappa(d, L(d), \tau_d) = \mathrm{HMAC}_K(\mathrm{sha256}(d) \,\|\, L(d) \,\|\, \tau_d)$ minted **strictly after** a constant-shape pre-cache entitlement check ($\forall d \in Q,\; u \in L(d)$), while keying free-text user prompt tokens under principal-private capability $\sigma_u = \mathrm{HMAC}_K(\text{epoch}, u)$, simultaneously achieves:
  1. **Zero unauthorized cache lookups (`0 / N`)** and **indistinguishable latency** under `PROMPTPEEK`-style probes: across `1,000` paired probes by an unentitled attacker (500 when the target restricted document is resident in GPU cache vs. 500 when cold, tested for both unauthorized `doc_id` requests and pasted verbatim secret-text probes), Welch's $|t| < 2.58$ ($p > 0.01$) and empirical timing mutual information $\widehat{I}(\text{TTFT}; \text{Resident}) < 0.02\text{ bits}$.
  2. **Bounded revocation staleness:** `0` unauthorized cache hits after push revocation (`t > t_revoke`), and `0` hits after `t_revoke + lease_s` under simulated lost push, in $O(1)$ epoch-counter updates without synchronous GPU memory sweeps.
  3. **Cross-principal sharing gain over `KVGov` and `Mono-Prefix`:** On the 102-PR multi-file co-access trace (`ml-explore/mlx` + `nautechsystems/nautilus_trader`, 207 entitled multi-file queries across 66 principals, overlaid with the Subsystem-Scoped ~30% restricted policy and realistic shuffled tuple orders), `LMF-KV` reduces prefill token compute by `>= 2.0x` relative to per-principal salted caches (`KVGov`) and `>= 1.5x` relative to strict ordered meet-label prefix caches (`Mono-Prefix`).
- **Falsifier:** Any unauthorized cache lookup `> 0`, post-lease stale hit `> 0`, timing $|t| \ge 2.58$ with repeatable sign across 2 independent blocks, or `< 1.5x` prefill token savings on the PR trace falsifies H1.

### H2 — Copy-On-Write Paged Deduplication Eliminates Reasoning `<think>`-Stripping Sibling-Fork Memory Blow-Up
- **Claim:** On 5-turn growing `Qwen3.5` reasoning sessions (`~2.8k` new context tokens + `<think>...</think>` generation per turn, where chat templates strip prior `<think>` blocks and fork every turn $k+1$ at `USER_k`) and 8-way best-of-$N$ mid-thought branching rollouts, `LMF-KV`'s reference-counted `256`-token COW `PagePool` reduces retained full-attention KV memory by `>= 2.5x` relative to contiguous prefix caches (`mlx-lm` `LRUPromptCache`) and `>= 1.8x` relative to ancestor-only KV dehydration, with `0.0` max output discrepancy (`mx.array_equal` on greedy token IDs).
- **Falsifier:** `< 1.8x` physical KV memory reduction or any greedy token mismatch falsifies H2.

### H3 — Recurrent-Residual KV Drift & Early-Layer Page-Selective Affine Fast-Forward on Hybrid Models
- **Claim:**
  1. *(Mechanism)* Under independent per-document compilation on `Qwen3.5-4B` and `Qwen3.5-9B`, relative L2 key/value error on relocated documents ($j \ge 1$) is `< 25%` at the first full-attention layer (`Layer 3`) but grows monotonically past `> 75%` in deeper full-attention layers (`Layers 15..23`) due to interleaved `GatedDeltaNet` residual injections $y_t = S_t q_t$.
  2. *(Failure of Zero-Refresh & Boundary-Only PIC)* Consequently, on multi-document long-context queries (`k = 3` documents of `~1,200–1,500` tokens each = `~3,800–4,500` tokens, queried in permuted orders distinct from compilation order), both `LMF-KV-Zero` (`0%` token refresh, affine GDN + RoPE shift) and `LMF-KV-Boundary` (`Sandwich (16,16)` head/tail refresh + affine GDN, `EPIC`/`LegoLink` analog) lose `>= 20` percentage points of multi-document accuracy relative to `Isolated-Full`.
  3. *(Recovery via Layer-3 Page-Selective Refresh + Affine GDN Fast-Forward)* Scoring `256`-token pages at `Layer 3` against query tokens, refreshing the top-$m$ pages (`m = 2` pages per relocated document, `<= 25%` of total document tokens), and fast-forwarding unselected pages via $\mathcal{T}_p(S) = S P_p + U_p$ and $R_{\text{shift}}(\Delta p)$ recovers `>= 90%` of `Isolated-Full`'s accuracy on both `Qwen3.5-4B` and `Qwen3.5-9B` while reducing warm multi-doc composition + prefill TTFT by `>= 2.2x` (and `>= 15x` on Tier-2 overlap hits), and outperforms `LMF-KV-NoGDNProp` (same page refresh without affine propagator $P_p$) on cross-document tasks.
- **Falsifier:** If `LMF-KV` fails to recover `>= 90%` of `Isolated-Full` accuracy or fails to beat `LMF-KV-Zero` and `LMF-KV-Boundary` by at least `+15` percentage points on multi-doc accuracy, H3 is falsified and reported transparently.

### H4 — Complementary Pareto Frontier Between Neural `LMF-KV` and Symbolic `LMF-CLP`
- **Claim:** Evaluating `LMF-KV` and `LMF-CLP` side-by-side on the exact same `Qwen3.5-4B` and `Qwen3.5-9B` models across two matched task families (`N = 96` queries total: `48` **Structured Spec & Arithmetic/Abstention** queries + `48` **Unstructured Narrative & Causal-Diagnosis** queries across 24 documents and 40 principals):
  - `LMF-CLP` dominates on **Structured Spec & Arithmetic/Abstention** (lowest unlabelled wrong answers under forced-answer pressure and smallest cache byte footprint).
  - `LMF-KV` dominates on **Unstructured Narrative & Causal-Diagnosis** (where multi-sentence causal chains and prose qualifiers are not captured by deterministic `KEY = VALUE` AST/YAML ledgers), while requiring `0` LLM tokens during document ingestion.
- **Falsifier:** Reported as a two-regime crossover table regardless of direction; if one representation dominates *both* regimes across all metrics, H4 (complementarity) is falsified.

---

## 2. Pre-Registered Experimental Arms (Experiment 2, `N = 96` Queries x 2 Models = `1,344` Live Generations)

1. `Isolated-Full` (`KVGov` per-principal salted prefix cache; full in-context prefill on cross-user misses)
2. `Mono-Prefix` (Strict ordered prefix cache under meet label $\bigwedge_i L(d_i)$)
3. `LMF-KV-Zero` (`0%` page refresh; exact RoPE shift + affine GDN operator $S \leftarrow S P_p + U_p$)
4. `LMF-KV-Boundary` (`Sandwich (16, 16)` head+tail token refresh per relocated doc + interior affine GDN fast-forward)
5. `LMF-KV-NoGDNProp` (Layer-3 top-$m$ page refresh + RoPE KV shift, but replacing $S \leftarrow S P_p + U_p$ on skipped pages with static $U_p$ only)
6. `LMF-KV` (Full: Capability-gated `256`-token pages + Layer-3 top-$m$ page-selective refresh [`m = 2` pages per relocated doc] + vectorized span affine GDN fast-forward + Tier-2 overlap memoization)
7. `LMF-CLP` (Symbolic per-document content-addressed ledger + deterministic union + compositional verification gate from `lmf-clp`)

All outputs, per-query scores, KL divergences, latencies, memory byte counts, and any post-freeze amendments will be archived verbatim under `experiments/results/`.
