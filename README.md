# `LMF-KV`: Permission-Factored Paged KV & Affine Recurrent State Composition for Multi-Principal Hybrid LLM Serving

**Author:** Mahimn Patel (University of Toronto)  
**Pre-Registration:** Frozen prior to benchmark execution at [`experiments/PREREGISTRATION.md`](experiments/PREREGISTRATION.md) (`commit f230aaf`), with post-freeze baseline interface disclosure in [`experiments/PREREG_AMENDMENT_1.md`](experiments/PREREG_AMENDMENT_1.md).  
**Hardware & Stack:** Apple M5 Pro (`64 GB` unified memory), MLX `0.32.5`, `Qwen3.5-4B-4bit` and `Qwen3.5-9B-4bit` (32 layers: 24 `GatedDeltaNet` linear-attention layers interleaved 3:1 with 8 full-attention RoPE layers at indices `3, 7, 11, 15, 19, 23, 27, 31`).

---

## 1. Overview & Motivation

Serving multi-document, multi-tenant agent and RAG workloads on modern **hybrid recurrent-attention models** (`Qwen3.5`, `Qwen3-Next`, `Nemotron-H`, `Jamba`) exposes three coupled systems bottlenecks:

1. **Multi-Principal Cache Isolation vs. Cross-User Sharing (`PROMPTPEEK` vs. `KVGov`):** Global token-prefix caches leak whether another tenant has queried a restricted document or prompt (`1.000 bit` timing oracle). Existing defenses such as `KVGov` salt cache keys per principal, collapsing cross-user reuse to $1/U$ across teammates who share access to the same repository files, while `SafeKV` relies on binary public/private classifiers without bounded group revocation.
2. **Reasoning `<think>`-Stripping Sibling-Fork KV Duplication:** Chat templates for reasoning models (`Qwen3.5`) strip `<think>...</think>` blocks from prior turns, causing Turn $k+1$ to fork from `USER_k` rather than extending `ASSISTANT_k`. Contiguous and ancestor-dehydrated prefix caches retain duplicate `99%`-overlapping prefix KV allocations across sibling branches.
3. **Failure of Standard Position-Independent KV Composition (`CacheBlend` / `EPIC`) on 3:1 Hybrid Models:** On pure Transformers, boundary-token refresh (`EPIC` / `LegoLink`) repairs cross-document attention sinks. On 3:1 `GatedDeltaNet` + RoPE hybrids, we show mechanistically that even when all 24 linear-attention states are composed **exactly** via their right-affine matrix operators, interleaved `GatedDeltaNet` readouts $y_t = S_t q_t$ inject missing prefix context into every token's residual stream: relocated full-attention key drift is small at **`Layer 3` (`14.4%–16.3%`)** but climbs monotonically past **`72.7%–75.6%` by `Layer 23`**, collapsing zero-refresh (`58.3%–62.5%`) and `EPIC`-style boundary refresh (`50.0%–59.4%`).

### Core Mechanisms in `LMF-KV`

- **Constant-Shape Pre-Cache Authorization & Dual-Capability HMAC Addressing (`src/lmf_kv/acl.py`):** Requests verify $\forall d \in Q,\; u \in L(d)$ across the full document tuple without short-circuiting *before* any shared cache dictionary is touched (`0` unauthorized cache lookups). Entitled documents mint principal-independent capabilities $\kappa(d, v, L(d), \tau_d) = \mathrm{HMAC}_K(\mathrm{sha256}(d) \,\|\, v \,\|\, L(d) \,\|\, \tau_d)$ while raw free-text user prompts are isolated under principal-private $\sigma_u$, eliminating `PROMPTPEEK` probes while preserving `100%` intra-ACL sharing and $O(1)$ epoch-leased revocation (`[0, \Delta_{\text{lease}}]`).
- **Reference-Counted `256`-Token Copy-On-Write Paged KV Pool (`src/lmf_kv/page_pool.py`):** Deduplicates prefix-identical `256`-token full-attention KV pages across `<think>`-stripped sibling turns and best-of-$N$ rollouts with bit-exact (`mx.array_equal`) checkout.
- **Exact Right-Affine `GatedDeltaNet` Page Operators + Layer-3 Page-Selective Refresh (`src/lmf_kv/hybrid_ops.py`, `src/lmf_kv/engine.py`):**
  - Exploits the exact matrix right-affinity of the gated delta rule $S_t = S_{t-1}(g_t I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top \implies \mathcal{T}_p(S_{\text{in}}) = S_{\text{in}} P_p + U_p$, extracting $P_p \in \mathbb{R}^{H_v \times 128 \times 128}$ at full Metal SIMD kernel speed by passing $S_{\text{in}} = I_{128}, v \equiv \mathbf{0}$ into `gated_delta_update`.
  - Exploits the low (`< 17%`) drift at the first full-attention layer (`Layer 3`, `1/8` model depth) to score `256`-token pages against query tokens, refreshing only the top-$m$ (`m = 2`) pages per relocated document across all 32 layers while fast-forwarding unselected pages via $S \leftarrow S P_p + U_p$ and orthogonal RoPE shift $R_{\text{shift}}(\Delta p)$.

---

## 2. Key Empirical Results (Live Apple M5 Pro `64 GB` Benchmarks)

### A. Recurrent-Residual KV Drift & 7-Arm Multi-Document Hybrid Evaluation (`N = 96` Queries, `~6.4k` Doc Tokens/Query)

![Hybrid KV Drift and Ablations](figures/fig1_hybrid_kv_drift_and_ablations.png)

| Layer Index (Full-Attention) | `Layer 3` | `Layer 7` | `Layer 11` | `Layer 15` | `Layer 19` | `Layer 23` | `Layer 27` | `Layer 31` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-4B-4bit` Key / Val Rel. L2 Drift** | **`16.3%` / `14.6%`** | `32.8%` / `31.4%` | `57.8%` / `57.0%` | `67.8%` / `69.8%` | `71.6%` / `64.8%` | **`72.7%`** / `54.9%` | `68.7%` / `44.1%` | `67.4%` / `24.4%` |
| **`Qwen3.5-9B-4bit` Key / Val Rel. L2 Drift** | **`14.4%` / `14.3%`** | `31.2%` / `30.4%` | `57.4%` / `58.8%` | `69.2%` / `73.4%` | **`75.1%`** / `69.4%` | **`75.6%`** / `60.4%` | `71.7%` / `43.6%` | `70.3%` / `29.4%` |

#### Two-Regime Multi-Document Accuracy, KL Divergence, Hallucination Gate & Warm TTFT (`N = 96` Queries x 2 Models)

![Two-Regime Pareto Crossover](figures/fig3_two_regime_pareto_clp_vs_kv.png)

| Model & Arm | Overall Acc (`N=96`) | Regime A: Spec & Abstain (`48`) | Regime B: Incident Narrative (`48`) | Forced Near-Miss Wrong (`12`) | First-Token KL vs `Isolated` | Mean Warm TTFT (ms) | Tier-2 Hit TTFT (ms) | Cache Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-9B-4bit`** | | | | | | | | |
| `Isolated-Full` (`KVGov` salt) | `91.67%` | `83.33%` | `100.00%` | `12 / 12` | `0.0000` | `3,967.1` | — | `13,868 MB` |
| `Mono-Prefix` (ordered meet) | `91.67%` | `83.33%` | `100.00%` | `12 / 12` | `0.0000` | `2,753.5` | — | `13,701 MB` |
| `LMF-KV-Zero` (`0%` refresh) | `58.33%` | `60.42%` | `56.25%` | `12 / 12` | `0.0026` | `821.3` | `182.0` | `13,388 MB` |
| `LMF-KV-Boundary` (`EPIC` `16+16`) | `50.00%` | `43.75%` | `56.25%` | `12 / 12` | `0.0024` | `1,137.9` | `243.1` | `13,388 MB` |
| `LMF-KV-NoGDNProp` (static $U_p$) | `71.88%` | `77.08%` | `66.67%` | `12 / 12` | `0.0094` | `1,766.2` | `195.3` | `13,388 MB` |
| **`LMF-KV` (Ours, `m=2` pages)** | **`83.33%`** (`90.9%` rec.) | **`83.33%`** | **`83.33%`** | `12 / 12` | **`0.0007`** | **`1,694.6` (`2.34x`)** | **`242.3` (`16.37x`)** | `13,388 MB` |
| **`LMF-CLP` (Symbolic Ledger)** | `47.92%` | **`95.83%`** | `0.00%` | **`0 / 12`** | n/a | `428.4` | — | **`10.43 MB`** |
| **`Qwen3.5-4B-4bit`** | | | | | | | | |
| `Isolated-Full` (`KVGov` salt) | `93.75%` | `87.50%` | `100.00%` | `12 / 12` | `0.0000` | `2,438.8` | — | `13,868 MB` |
| `Mono-Prefix` (ordered meet) | `93.75%` | `87.50%` | `100.00%` | `12 / 12` | `0.0000` | `1,663.8` | — | `13,701 MB` |
| `LMF-KV-Zero` (`0%` refresh) | `62.50%` | `60.42%` | `64.58%` | `12 / 12` | `0.0421` | `503.3` | `120.8` | `13,388 MB` |
| `LMF-KV-Boundary` (`EPIC` `16+16`) | `59.38%` | `64.58%` | `54.17%` | `12 / 12` | `0.0245` | `776.3` | `176.7` | `13,388 MB` |
| `LMF-KV-NoGDNProp` (static $U_p$) | `76.04%` | `75.00%` | `77.08%` | `12 / 12` | `0.1297` | `1,187.7` | `152.5` | `13,388 MB` |
| **`LMF-KV` (Ours, `m=2` pages)** | **`87.50%`** (`93.3%` rec.) | `79.17%` | **`95.83%`** | `12 / 12` | **`0.0062`** | **`1,297.3` (`1.88x`)** | **`172.8` (`14.11x`)** | `13,388 MB` |
| **`LMF-CLP` (Symbolic Ledger)** | `47.92%` | **`95.83%`** | `0.00%` | **`0 / 12`** | n/a | `275.6` | — | **`10.43 MB`** |

### B. Paged Copy-On-Write Memory, 102-PR Sharing Trace & `PROMPTPEEK` Side-Channel Audit

![Systems Memory, Sharing, and Security](figures/fig2_systems_memory_sharing_security.png)

- **Reasoning Sibling-Fork & Branching KV Deduplication (H2):**
  - On 5-turn `14,000`-token `<think>`-stripping sessions (`Qwen3.5-4B` and `Qwen3.5-9B`), `CowPagedKvPool` cuts retained full-attention KV memory from `2,635.0 MB` (contiguous LRU) and `1,327.5 MB` (ancestor-dehydrated) down to **`479.5 MB` (`5.50x` and `2.77x` reductions)** across `59` physical `256`-token pages with **`5/5` bit-exact greedy continuations**.
  - On 8-way best-of-$N$ mid-thought rollouts (`4,096` shared + `160` rollout tokens), physical KV RAM drops from `1,064.0 MB` to **`168.0 MB` (`6.33x` reduction, `8/8` bit-exact)**.
- **Real 102-PR Co-Access Trace Sharing (`ml-explore/mlx` + `nautechsystems/nautilus_trader`, `66` principals, H1.3):**
  - On the 2-turn interactive PR review trace (`414` entitled multi-file queries), `LMF-KV` reduces prefill compute from `2.12M` tokens (`KVGov`) and `1.90M` tokens (`Mono-Prefix`) down to **`0.93M` tokens (`2.29x` vs. `KVGov`, `2.05x` vs. `Mono-Prefix`, `3.03x` vs. unshared)**.
- **`PROMPTPEEK` Timing Side-Channel & Bounded Lease Revocation (H1.1 & H1.2):**
  - **`0 / 2,000` unauthorized shared-cache lookups**; `0 / 100` stale hits after push revocation (`~24 us` $O(1)$ epoch bump while preserving `100 / 100` peer Tier-2 hits); `0 / 100` stale hits after `30s` lease expiry under simulated lost push.
  - While an unprotected global prefix cache leaks **`1.0000 bit`** (`0.15 ms` Hot vs. `117.10 ms` Cold, $|t| = 35.96$), `LMF-KV` leaks **`0.0022 bits`** ($|t| = 0.82, p = 0.41$) on stationary unauthorized `doc_id` probes and **`0.0000 bits`** ($|t| = 0.11, p = 0.91$) on verbatim pasted secret-text probes.

---

## 3. Scope Boundaries & Honest Limitations

1. **Operator Memory Footprint vs. Symbolic Ledgers (`13.4 GB` vs. `10.4 MB`):** Storing explicit per-page affine `GatedDeltaNet` propagators $(P_p, U_p) \in \mathbb{R}^{24 \times 32 \times 128 \times 128}$ in `bfloat16` costs `50.33 MB` per `256`-token page (`~558 MB` per `2,131`-token document). Symbolic `LMF-CLP` ledgers are **`1,283x` smaller (`10.43 MB` total)** and enforce **`0 / 12` forced-answer hallucinations** on structured specs, whereas `LMF-KV` dominates on unstructured prose diagnosis (`95.8%` / `83.3%` vs. `0.0%` with zero ingestion LLM cost). A hybrid router storing `LMF-CLP` ledgers for code/YAML specs and `LMF-KV` pages (or larger `512–1024` operator strides) for active unstructured documents combines both regimes.
2. **Non-Adjacent Page Reassembly Overhead on Small Models:** At `~6.4k` tokens/query (`9` pages/doc), refreshing non-adjacent pages in pure Python calls `mx.concatenate` across `[8, 1, 4, T, 256]` buffers per selected span. On `Qwen3.5-9B-4bit`, compute dominates copy overhead (`2.34x` warm TTFT speedup, meeting H3.3 `>= 2.2x`); on smaller `Qwen3.5-4B-4bit`, un-fused `mx.concatenate` limits overall warm TTFT speedup to `1.88x` (`14.11x` on Tier-2 hits). A paged scatter-attention Metal kernel eliminates these intermediate KV concatenations entirely.

---

## 4. Repository Layout & One-Command Reproduction

```text
lmf-kv/
├── src/lmf_kv/
│   ├── acl.py          # Constant-shape LeaseAuthorizer & dual-capability HMAC minting
│   ├── page_pool.py    # 256-token copy-on-write ref-counted physical KV PagePool
│   ├── hybrid_ops.py   # Vectorized RoPE key relocation & right-affine GatedDeltaNet operators
│   └── engine.py       # Two-tier Layer-3 page-selective LmfKvHybridEngine & baselines
├── tests/
│   └── test_invariants.py  # 6 adversarial security, revocation, COW, and algebraic invariant suites
├── experiments/
│   ├── PREREGISTRATION.md          # Frozen hypotheses & falsification thresholds (commit f230aaf)
│   ├── PREREG_AMENDMENT_1.md       # Post-freeze baseline interface & tie-binning disclosure
│   ├── exp1_systems_and_security.py
│   ├── exp2_hybrid_pareto_mlx.py
│   ├── make_figures.py
│   └── results/                    # Verbatim JSON outputs (exp1, exp2, and archived v0_raw)
├── figures/                        # Vector PDF and 300-DPI PNG figures
└── paper/                          # LaTeX source & compiled working papers (main_preprint.pdf, main_anonymous.pdf)
```

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[dev]"
.venv/bin/pytest -v
HF_HUB_DISABLE_XET=1 .venv/bin/python experiments/exp1_systems_and_security.py
HF_HUB_DISABLE_XET=1 .venv/bin/python experiments/exp2_hybrid_pareto_mlx.py
.venv/bin/python experiments/make_figures.py
```
