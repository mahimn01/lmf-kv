# Post-Freeze Disclosure & Interface Amendment (`PREREG_AMENDMENT_1.md`)

**Date:** `2026-12-08`  
**Frozen Pre-Registration (Unmodified):** [`experiments/PREREGISTRATION.md`](PREREGISTRATION.md) (`commit f230aaf`)  
**Archived Raw Un-Amended Run:** [`experiments/results/exp2_hybrid_pareto_v0_raw.json`](results/exp2_hybrid_pareto_v0_raw.json)

---

## 1. Interface Bug Fix in Baseline Arm 7 (`LMF-CLP`) Query Preprocessing

- **Observation in `v0_raw`:** On initial execution of `exp2_hybrid_pareto_mlx.py`, all 6 neural arms ran cleanly, while Arm 7 (`LMF-CLP`) scored `12/12` (`100%`) on `cross_doc_bool` and `12/12` (`100%`) on `near_miss_abstention` (`0/12` unlabelled hallucinations under forced pressure) yet `0/12` on `interior_lookup` and `0/12` on `cross_doc_arith`, all failing with `gate_reason = "target_not_witnessed"`.
- **Root Cause:** `lmf_clp.ledger.select_working_window` extracts every backticked substring (`_BACKTICK_IDENT`) as a required symbol identifier whose leaf (`target.rsplit(".", 1)[-1]`) must appear inside a cited witnessing span. In `exp2_hybrid_pareto_mlx.py`, `A_lookup_*` and `A_arith_*` wrapped document file paths (e.g., `` `payments/spec_limits.py` ``, `` `payments/capacity_policy.yaml` ``) in backticks alongside the constant identifiers, causing `verify_compositional_answer` to demand the file extension token `"py"` / `"yaml"` inside the quoted assignment line.
- **Remediation:** Added `_strip_filename_backticks` solely for Arm 7 (`LMF-CLP`) input to `select_working_window` so only symbol identifiers remain backticked (matching `lmf-clp`'s contract). None of the 6 neural arms (`Isolated-Full`, `Mono-Prefix`, `LMF-KV-Zero`, `LMF-KV-Boundary`, `LMF-KV-NoGDNProp`, `LMF-KV`) were modified or re-run; `v0_raw` is preserved verbatim.

## 2. Corpus Token Length & Mach-Tick Quantile Tie-Preservation Disclosure

- **Corpus Token Length:** Deterministic procedural padding in `exp2_hybrid_pareto_mlx.py` produced 24 documents averaging `2,131.0` tokens/doc (`min = 1,047`, `max = 2,834`), yielding `~6,393` document tokens per 3-document query (roughly `1.5x` longer than the `~3,800–4,500`-token estimate in `PREREGISTRATION.md`). All accuracy and latency ratios are reported directly at this `~6.4k`-token context length without down-trimming: `Qwen3.5-9B-4bit` met every H3 threshold including `2.34x` warm TTFT speedup (`>= 2.2x`) and `16.37x` Tier-2 speedup (`>= 15x`), while `Qwen3.5-4B-4bit` achieved `93.3%` accuracy recovery (`>= 90%`) and `1.88x` warm TTFT (`14.11x` Tier-2) due to non-adjacent Python `mx.concatenate` KV reassembly overhead across 9-page documents.
- **Tie-Preserving Quantile Binning for Sub-Microsecond Refusals (`_binned_mutual_information_bits`):** On Apple Silicon (`24 MHz` Mach timer = `41.67 ns` quanta), `1.47 us` pre-cache refusals contain many exact ties (`~35` clock ticks). An initial rank-based discretizer sorted `range(n)` over `hot_ms + cold_ms` with Python's stable Timsort, splitting tied `41.67 ns` ticks by array index (`i < 500` vs `i >= 500`, violating $x_1 = x_2 \implies B(x_1) = B(x_2)$). Replacing index-rank binning with value-threshold binning (`bisect.bisect_right` on empirical decile edges) preserves identical values in the same bin as required by the Data Processing Inequality.
