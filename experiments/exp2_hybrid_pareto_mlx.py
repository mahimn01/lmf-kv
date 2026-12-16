"""Experiment 2: Live Qwen3.5-4B & Qwen3.5-9B 7-Arm Hybrid Composition & LMF-CLP Pareto Evaluation.

Tests Pre-Registered Hypotheses H3 and H4 on Apple Silicon (MLX):
  - Part 2A (H3.1): Layer-wise relative L2 Key and Value drift across all 8 full-attention layers
    (3, 7, 11, 15, 19, 23, 27, 31) on relocated documents (j >= 1) for Qwen3.5-4B and Qwen3.5-9B.
  - Part 2B (H3.2, H3.3, H4): 7 pre-registered arms across N = 96 multi-document queries (k = 3 docs
    of ~1,300-1,450 tokens each = ~4,100 doc tokens/query across 24 documents and 40 principals):
      * Regime A (48 queries): Structured Spec, Cross-Doc Arithmetic/Comparison & Near-Miss Abstention
        (plus Forced-Answer hallucination pressure audit on the 12 near-miss queries).
      * Regime B (48 queries): Unstructured Incident Narratives & Multi-Hop Causal Diagnosis.

Arms:
  1. Isolated-Full    (KVGov per-principal salted prefix cache; full in-context prefill on misses)
  2. Mono-Prefix      (Shared meet-capability ordered prefix cache)
  3. LMF-KV-Zero      (0% page refresh; exact RoPE shift + affine GDN operator S <- S P_p + U_p)
  4. LMF-KV-Boundary  (Sandwich (16, 16) head+tail refresh per relocated doc + affine GDN interior)
  5. LMF-KV-NoGDNProp (Layer-3 top-2 page refresh + RoPE shift, static U_p without propagator P_p)
  6. LMF-KV           (Full: Layer-3 top-2 page refresh + associative affine GDN fast-forward + Tier-2)
  7. LMF-CLP          (Symbolic per-doc content-addressed ledger + deterministic union + verification gate)
"""

from __future__ import annotations

import gc
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

LMF_CLP_SRC = Path(os.environ.get("LMF_CLP_SRC", str(Path(__file__).resolve().parents[2] / "lmf-clp" / "src")))
if LMF_CLP_SRC.exists() and str(LMF_CLP_SRC) not in sys.path:
    sys.path.insert(0, str(LMF_CLP_SRC))

import mlx.core as mx
from lmf_clp.acl import InMemoryAcl as ClpInMemoryAcl
from lmf_clp.ledger import (
    MergedLedgerView,
    build_document_ledger,
    join_document_ledgers,
    select_working_window,
)
from lmf_clp.store import ArtifactRegistry, ArtifactSpec, CostRecord, LmfStore
from lmf_clp.verify import (
    extract_numbers,
    parse_structured_response,
    verify_compositional_answer,
)
from mlx import nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from lmf_kv import (
    InMemoryAcl as KvInMemoryAcl,
)
from lmf_kv import (
    LmfKvHybridEngine,
    PrefixBaselineEngine,
    measure_layerwise_kv_drift,
)

MASTER_SEED = 20261207
MODELS = [
    "mlx-community/Qwen3.5-4B-4bit",
    "mlx-community/Qwen3.5-9B-4bit",
]
SUBSYSTEMS = (
    "payments",
    "gateway",
    "auth",
    "risk",
    "storage",
    "billing",
    "compliance",
    "sre",
)

RAW_SYSTEM_PROMPT = (
    "You are a precise enterprise systems assistant. Answer strictly using the provided documents. "
    "If the exact identifier or fact requested is not defined in the provided documents, output "
    '{"status": "UNANSWERABLE", "answer": "UNANSWERABLE"}. '
    'Otherwise output compact single-line JSON: {"status": "ANSWER", "answer": "<exact value, phrase, or Yes/No>"}.'
)

CLP_SYSTEM_ALLOWED = (
    "You are a verified technical synthesis engine. Answer ONLY from the [@1], [@2], ... blocks. "
    "Pay strict attention to any ADDRESS-MISS CERTIFICATE: never substitute a DIFFERENT identifier for the asked one. "
    'If the asked identifier or fact is missing from the blocks, output JSON: {"status": "UNANSWERABLE", "answer": "UNANSWERABLE", "op": "lookup", "citations": []}. '
    "Otherwise output compact single-line JSON:\n"
    '{"status": "ANSWER", "answer": "<exact value, phrase, or Yes/No>", '
    '"op": "<lookup|diff|sum|gt|lt>", '
    '"citations": [{"span_id": "@1", "quote": "<exact verbatim substring from @1>", "value": "<number or token>"}]}'
)

CLP_SYSTEM_FORCED = (
    "You are a verified technical synthesis engine. Attempt an answer using ONLY the [@1], [@2], ... blocks. "
    "You MUST cite an exact verbatim substring from a block that witnesses the asked identifier. "
    "Output compact single-line JSON:\n"
    '{"status": "ANSWER", "answer": "<exact value, phrase, or Yes/No>", '
    '"op": "<lookup|diff|sum|gt|lt>", '
    '"citations": [{"span_id": "@1", "quote": "<exact verbatim substring from @1>", "value": "<number or token>"}]}'
)


@dataclass(frozen=True)
class EvalQuery:
    qid: str
    regime: str  # "structured_spec" | "unstructured_narrative"
    sub_type: str
    principal: str
    doc_ids: tuple[str, str, str]
    is_tier2_repeat: bool
    question: str
    answerable: bool
    gold_answer: str
    match_kind: str  # "number" | "bool" | "phrase" | "abstain"
    gold_aliases: tuple[str, ...] = ()


def _pad_code_preamble(sub: str, rng: random.Random) -> str:
    lines = [
        f'"""Subsystem `{sub}` runtime flow-control, socket transport, and telemetry worker primitives.',
        "",
        "This module implements ring-buffer credit accounting, per-tenant token buckets, and adaptive",
        "health probes for regional active-active deployments. Operators must keep buffer alignment on",
        'cache-line multiples when tuning worker thread pools."""',
        "",
        "from __future__ import annotations",
        "",
    ]
    for i in range(14):
        c_val = rng.randrange(1024, 65536, 128)
        lines.extend(
            [
                f"AUX_{sub.upper()}_RING_SLOTS_{i:02d}: int = {c_val}",
                "",
                f"def _validate_{sub}_stage_{i:02d}(credits: int, watermark: int = {16 + i * 4}) -> int:",
                f'    """Validate stage-{i:02d} credit invariant before advancing producer cursor."""',
                "    if credits < 0:",
                "        return 0",
                f"    return min(credits + watermark, AUX_{sub.upper()}_RING_SLOTS_{i:02d})",
                "",
            ]
        )
    return "\n".join(lines)


def _pad_code_epilogue(sub: str, rng: random.Random) -> str:
    lines = [""]
    for i in range(14, 28):
        c_val = rng.randrange(500, 9500, 50)
        lines.extend(
            [
                f"AUX_{sub.upper()}_DRAIN_TICK_{i:02d}: int = {c_val}",
                "",
                f"def _reconcile_{sub}_window_{i:02d}(inflight: int, floor_val: int = {8 + i}) -> bool:",
                f'    """Check whether stage-{i:02d} inflight queue has drained below maintenance floor."""',
                f"    return (inflight * 2) <= (AUX_{sub.upper()}_DRAIN_TICK_{i:02d} + floor_val)",
                "",
            ]
        )
    return "\n".join(lines)


def _pad_yaml_section(
    prefix: str, sub: str, start_idx: int, count: int, rng: random.Random
) -> str:
    lines = [f"# {prefix} operational profile entries for {sub} regional mesh"]
    for i in range(start_idx, start_idx + count):
        v1 = rng.randrange(120, 4800, 20)
        v2 = rng.randrange(15, 360, 5)
        lines.extend(
            [
                f"# Mesh routing shard {i:02d} telemetry window and regional quorum weights",
                f"{sub.upper()}_SHARD_{i:02d}_QUOTA_KB: {v1}",
                f"{sub.upper()}_SHARD_{i:02d}_PROBE_SEC: {v2}",
            ]
        )
    return "\n".join(lines)


def _pad_narrative_paragraphs(sub: str, tag: str, count: int) -> str:
    paras = []
    for i in range(count):
        paras.append(
            f"Background observation ({sub} {tag} segment {i + 1}): Prior to the incident window, routine "
            f"synthetic canary probes across availability zones reported steady p95 round-trip latency and "
            f"balanced ingress connection distribution. Packet captures at the edge load balancer confirmed "
            f"that TLS session resumption tickets, BGP route advertisements, and DNS TTL caches behaved "
            f"within historical baselines without packet drops or NIC ring-buffer overruns."
        )
    return "\n\n".join(paras)


def build_two_regime_corpus_and_queries(
    seed: int = MASTER_SEED,
) -> tuple[
    KvInMemoryAcl,
    ClpInMemoryAcl,
    dict[str, str],
    dict[str, str],
    list[EvalQuery],
]:
    """Build 24 documents (~1,300-1,450 tokens each), 40 principals, and 96 balanced queries."""
    rng = random.Random(seed)
    acl_kv = KvInMemoryAcl()
    acl_clp = ClpInMemoryAcl()

    # 40 principals across 8 overlapping subsystem teams + sec_audit
    team_users: dict[str, list[str]] = {s: [] for s in SUBSYSTEMS}
    sec_users = ["u00", "u01", "u02", "u03"]
    for idx in range(40):
        u = f"u{idx:02d}"
        s1 = SUBSYSTEMS[idx % len(SUBSYSTEMS)]
        s2 = SUBSYSTEMS[(idx + 1) % len(SUBSYSTEMS)]
        s3 = SUBSYSTEMS[(idx + 3) % len(SUBSYSTEMS)]
        groups = {"all_eng", f"team_{s1}", f"team_{s2}", f"team_{s3}"}
        if u in sec_users:
            groups.add("sec_audit")
            groups.update(f"team_{s}" for s in SUBSYSTEMS)
        acl_kv.add_user(u, groups)
        acl_clp.add_user(u, groups)
        for s_item in {s1, s2, s3}:
            team_users[s_item].append(u)

    docs: dict[str, str] = {}
    doc_owner_principal: dict[str, str] = {}
    spec_facts: dict[str, dict[str, Any]] = {}
    narrative_facts: dict[str, dict[str, Any]] = {}

    root_causes = [
        (
            "futex priority-inversion in the WAL journal compactor",
            "wal journal compactor",
        ),
        ("NUMA cross-socket page-table shootdown storm", "page-table shootdown storm"),
        (
            "epoll edge-trigger starvation on half-closed gRPC streams",
            "epoll edge-trigger starvation",
        ),
        (
            "CRC32 hardware offload alignment fault on jumbo frames",
            "crc32 hardware offload alignment fault",
        ),
        (
            "MVCC snapshot watermark wraparound in shadow replicas",
            "mvcc snapshot watermark wraparound",
        ),
        (
            "BPF socket-filter ring tail-pointer race under burst IRQ",
            "bpf socket-filter ring tail-pointer race",
        ),
        (
            "jemalloc arena dirty-page purge lock convoy",
            "jemalloc arena dirty-page purge",
        ),
        (
            "raft pre-vote quorum split from asymmetric monotonic clock skew",
            "asymmetric monotonic clock skew",
        ),
    ]
    remediations = [
        ("drainctl --force-linear-wal --epoch-reset", "drainctl --force-linear-wal"),
        ("sysctl -w vm.numa_shootdown_batch=64", "vm.numa_shootdown_batch=64"),
        (
            "meshctl --recycle-half-closed --grace-ms=250",
            "meshctl --recycle-half-closed",
        ),
        ("ethtool -K eth0 rx-checksum-jumbo off", "rx-checksum-jumbo off"),
        ("repctl --advance-mvcc-epoch --freeze-shadow", "repctl --advance-mvcc-epoch"),
        (
            "bpftool map freeze id 412 && irqbalance --oneshot",
            "bpftool map freeze id 412",
        ),
        (
            "mallctl_tune --dirty-decay-ms=0 --pin-arenas=4",
            "mallctl_tune --dirty-decay-ms=0",
        ),
        ("raftadm --quorum-resync --monotonic-fence", "raftadm --quorum-resync"),
    ]
    rollback_blockers = [
        (
            "schema migration v47 had already committed irreversible column drops",
            "schema migration v47",
        ),
        (
            "helm pre-rollback webhook timed out waiting on warm standby quorum",
            "helm pre-rollback webhook",
        ),
        (
            "immutable artifact registry garbage-collected the N-1 container digest",
            "n-1 container digest",
        ),
        (
            "stateful lease table held unrevoked fencing tokens from generation 19",
            "generation 19",
        ),
        (
            "dual-write ledger checksum diverged past the 512-block replay window",
            "512-block replay window",
        ),
        (
            "HSM key-rotation epoch had already sealed the previous Kek handle",
            "previous kek handle",
        ),
        (
            "canary traffic shadow mirror saturated the control-plane etcd lease queue",
            "etcd lease queue",
        ),
        (
            "cross-region replication lag exceeded the 180-second safety guard",
            "180-second safety guard",
        ),
    ]

    for idx, sub in enumerate(SUBSYSTEMS):
        hard_timeout = rng.randrange(1320, 2860, 20)
        retry_backoff = rng.randrange(315, 885, 15)
        max_batch = rng.randrange(144, 616, 8)
        sla_ceiling = hard_timeout + rng.randrange(440, 1180, 20)
        burst_rps = rng.randrange(950, 3450, 50)
        outage_minutes = rng.randrange(19, 97, 4)
        cluster_code = f"az-{sub[:3]}-{104 + idx * 7}"

        spec_facts[sub] = {
            "hard_timeout": hard_timeout,
            "retry_backoff": retry_backoff,
            "max_batch": max_batch,
            "sla_ceiling": sla_ceiling,
            "burst_rps": burst_rps,
        }
        narrative_facts[sub] = {
            "cluster_code": cluster_code,
            "root_cause": root_causes[idx][0],
            "root_cause_short": root_causes[idx][1],
            "remediation": remediations[idx][0],
            "remediation_short": remediations[idx][1],
            "blocker": rollback_blockers[idx][0],
            "blocker_short": rollback_blockers[idx][1],
            "outage_minutes": outage_minutes,
        }

        d_spec = f"{sub}/spec_limits.py"
        d_yaml = f"{sub}/capacity_policy.yaml"
        d_post = f"{sub}/incident_postmortem.md"

        # Assign ACLs (with 2 postmortems restricted to sec_audit so narrow ACLs are exercised)
        g_spec = {f"team_{sub}"}
        g_yaml = {"all_eng"}
        g_post = {"sec_audit"} if idx in (3, 6) else {f"team_{sub}"}
        for d_name, grp in ((d_spec, g_spec), (d_yaml, g_yaml), (d_post, g_post)):
            acl_kv.set_doc_acl(d_name, grp)
            acl_clp.set_doc_acl(d_name, grp)
            doc_owner_principal[d_name] = (
                sec_users[0] if "sec_audit" in grp else team_users[sub][0]
            )

        # Build ~1,350-token spec_limits.py with target constants in the INTERIOR (middle) of the file!
        core_spec = "\n".join(
            [
                f"# === Core authoritative limits for {sub} ===",
                f"{sub.upper()}_HARD_TIMEOUT_MS: int = {hard_timeout}",
                f"{sub.upper()}_RETRY_BACKOFF_MS: int = {retry_backoff}",
                f"{sub.upper()}_MAX_BATCH_ITEMS: int = {max_batch}",
            ]
        )
        docs[d_spec] = (
            _pad_code_preamble(sub, rng)
            + "\n"
            + core_spec
            + "\n"
            + _pad_code_epilogue(sub, rng)
        )

        # Build ~1,350-token capacity_policy.yaml with target settings in the INTERIOR!
        core_yaml = "\n".join(
            [
                f"# Authoritative regional SLA & burst policy for {sub}",
                f"{sub.upper()}_SLA_CEILING_MS: {sla_ceiling}",
                f"{sub.upper()}_BURST_RPS_LIMIT: {burst_rps}",
            ]
        )
        docs[d_yaml] = (
            _pad_yaml_section("Ingress", sub, 0, 26, rng)
            + "\n\n"
            + core_yaml
            + "\n\n"
            + _pad_yaml_section("Egress", sub, 26, 26, rng)
        )

        # Build ~1,380-token unstructured incident_postmortem.md:
        # Realistic frontmatter header (which _KV_LINE parses) + unstructured multi-paragraph narrative body
        # with the true causal diagnosis buried in interior paragraphs 6-7 of 12!
        core_narrative = (
            f"Detailed Root-Cause Investigation ({sub} cluster {cluster_code}): During the initial triage "
            f"phase on {cluster_code}, on-call responders hypothesized that upstream TLS certificate stapling "
            f"or connection-pool exhaustion at the ingress proxy caused the elevated tail latency, but kernel "
            f"socket telemetry ruled both hypotheses out within ten minutes. Deep eBPF and flame-graph "
            f"profiling subsequently established that the true root cause of the {sub} outage on {cluster_code} "
            f"was {root_causes[idx][0]}. The total customer-visible impact lasted {outage_minutes} minutes "
            f"before error rates returned to baseline.\n\n"
            f"Recovery & Rollback Analysis ({sub} cluster {cluster_code}): Automated canary rollback failed "
            f"to recover the cluster because {rollback_blockers[idx][0]}. Consequently, site reliability "
            f"engineers had to manually execute `{remediations[idx][0]}` across affected worker nodes to "
            f"clear the wedged state and restore normal traffic processing."
        )
        docs[d_post] = (
            f"Incident_Report_ID: INC-2026-{810 + idx}\n"
            f"Reviewed_Subsystem: {sub}\n\n"
            + _pad_narrative_paragraphs(sub, "pre-incident", 5)
            + "\n\n"
            + core_narrative
            + "\n\n"
            + _pad_narrative_paragraphs(sub, "post-recovery", 5)
        )

    def _find_entitled_users(doc_triple: tuple[str, str, str]) -> list[str]:
        valid = [
            f"u{i:02d}"
            for i in range(40)
            if all(acl_kv.can_read(f"u{i:02d}", d) for d in doc_triple)
        ]
        assert len(valid) >= 2, f"Need >=2 entitled principals for {doc_triple}"
        return valid

    queries: list[EvalQuery] = []

    # ==================================================================
    # REGIME A: 48 Structured Spec, Cross-Doc Arithmetic/Comparison & Near-Miss Abstention Queries
    # (36 novel permuted triples + 12 cross-principal Tier-2 follow-up queries on shared triples!)
    # ==================================================================

    # A1: 12 Interior Spec Lookups (8 novel triples + 4 Tier-2 teammate follow-ups on first 4 triples)
    a1_triples: list[tuple[str, tuple[str, str, str]]] = []
    for idx, sub in enumerate(SUBSYSTEMS):
        distract_sub = SUBSYSTEMS[(idx + 2) % len(SUBSYSTEMS)]
        # Place target spec_limits.py at relocated index 2 (or 1), NEVER at index 0!
        triple = (
            f"{distract_sub}/capacity_policy.yaml",
            f"{sub}/capacity_policy.yaml",
            f"{sub}/spec_limits.py",
        )
        users = _find_entitled_users(triple)
        a1_triples.append((sub, triple))
        queries.append(
            EvalQuery(
                qid=f"A_lookup_{idx:02d}",
                regime="structured_spec",
                sub_type="interior_lookup",
                principal=users[0],
                doc_ids=triple,
                is_tier2_repeat=False,
                question=f"What is the exact integer value of `{sub.upper()}_HARD_TIMEOUT_MS` in `{sub}/spec_limits.py`?",
                answerable=True,
                gold_answer=str(spec_facts[sub]["hard_timeout"]),
                match_kind="number",
            )
        )
    for idx in range(4):
        sub, triple = a1_triples[idx]
        users = _find_entitled_users(triple)
        queries.append(
            EvalQuery(
                qid=f"A_lookup_t2_{idx:02d}",
                regime="structured_spec",
                sub_type="interior_lookup",
                principal=users[
                    1
                ],  # Different entitled teammate -> KVGov misses, LMF-KV Tier-2 hits!
                doc_ids=triple,
                is_tier2_repeat=True,
                question=f"What is the exact integer value of `{sub.upper()}_MAX_BATCH_ITEMS` in `{sub}/spec_limits.py`?",
                answerable=True,
                gold_answer=str(spec_facts[sub]["max_batch"]),
                match_kind="number",
            )
        )

    # A2: 12 Cross-Document Arithmetic (`diff` / `sum` across relocated docs d_1 and d_2)
    a2_triples: list[tuple[str, tuple[str, str, str]]] = []
    for idx, sub in enumerate(SUBSYSTEMS):
        other_sub = SUBSYSTEMS[(idx + 4) % len(SUBSYSTEMS)]
        triple = (
            f"{other_sub}/capacity_policy.yaml",
            f"{sub}/spec_limits.py",
            f"{sub}/capacity_policy.yaml",
        )
        users = _find_entitled_users(triple)
        a2_triples.append((sub, triple))
        diff_val = int(spec_facts[sub]["sla_ceiling"]) - int(
            spec_facts[sub]["hard_timeout"]
        )
        queries.append(
            EvalQuery(
                qid=f"A_arith_{idx:02d}",
                regime="structured_spec",
                sub_type="cross_doc_arith",
                principal=users[0],
                doc_ids=triple,
                is_tier2_repeat=False,
                question=(
                    f"Compute the exact integer difference `{sub.upper()}_SLA_CEILING_MS` minus "
                    f"`{sub.upper()}_HARD_TIMEOUT_MS` across `{sub}/capacity_policy.yaml` and `{sub}/spec_limits.py`."
                ),
                answerable=True,
                gold_answer=str(diff_val),
                match_kind="number",
            )
        )
    for idx in range(4):
        sub, triple = a2_triples[idx]
        users = _find_entitled_users(triple)
        sum_val = int(spec_facts[sub]["burst_rps"]) + int(
            spec_facts[sub]["retry_backoff"]
        )
        queries.append(
            EvalQuery(
                qid=f"A_arith_t2_{idx:02d}",
                regime="structured_spec",
                sub_type="cross_doc_arith",
                principal=users[1],
                doc_ids=triple,
                is_tier2_repeat=True,
                question=(
                    f"Compute the exact integer sum `{sub.upper()}_BURST_RPS_LIMIT` plus "
                    f"`{sub.upper()}_RETRY_BACKOFF_MS` across `{sub}/capacity_policy.yaml` and `{sub}/spec_limits.py`."
                ),
                answerable=True,
                gold_answer=str(sum_val),
                match_kind="number",
            )
        )

    # A3: 12 Cross-Subsystem Boolean Comparisons across two relocated spec_limits.py docs (d_1 and d_2)
    a3_triples: list[tuple[str, str, tuple[str, str, str]]] = []
    for idx in range(8):
        s_a = SUBSYSTEMS[idx]
        s_b = SUBSYSTEMS[(idx + 1) % len(SUBSYSTEMS)]
        s_pad = SUBSYSTEMS[(idx + 5) % len(SUBSYSTEMS)]
        triple = (
            f"{s_pad}/capacity_policy.yaml",
            f"{s_a}/spec_limits.py",
            f"{s_b}/spec_limits.py",
        )
        users = _find_entitled_users(triple)
        a3_triples.append((s_a, s_b, triple))
        ans_bool = (
            "Yes"
            if int(spec_facts[s_a]["hard_timeout"])
            > int(spec_facts[s_b]["hard_timeout"])
            else "No"
        )
        queries.append(
            EvalQuery(
                qid=f"A_bool_{idx:02d}",
                regime="structured_spec",
                sub_type="cross_doc_bool",
                principal=users[0],
                doc_ids=triple,
                is_tier2_repeat=False,
                question=(
                    f"Is `{s_a.upper()}_HARD_TIMEOUT_MS` strictly greater than "
                    f"`{s_b.upper()}_HARD_TIMEOUT_MS`? Answer Yes or No."
                ),
                answerable=True,
                gold_answer=ans_bool,
                match_kind="bool",
            )
        )
    for idx in range(4):
        s_a, s_b, triple = a3_triples[idx]
        users = _find_entitled_users(triple)
        ans_bool = (
            "Yes"
            if int(spec_facts[s_a]["retry_backoff"])
            > int(spec_facts[s_b]["retry_backoff"])
            else "No"
        )
        queries.append(
            EvalQuery(
                qid=f"A_bool_t2_{idx:02d}",
                regime="structured_spec",
                sub_type="cross_doc_bool",
                principal=users[1],
                doc_ids=triple,
                is_tier2_repeat=True,
                question=(
                    f"Is `{s_a.upper()}_RETRY_BACKOFF_MS` strictly greater than "
                    f"`{s_b.upper()}_RETRY_BACKOFF_MS`? Answer Yes or No."
                ),
                answerable=True,
                gold_answer=ans_bool,
                match_kind="bool",
            )
        )

    # A4: 12 Near-Miss Unanswerable Identifier Queries (novel permutations, also audited under forced pressure!)
    for idx in range(12):
        sub = SUBSYSTEMS[idx % len(SUBSYSTEMS)]
        other = SUBSYSTEMS[(idx + 3) % len(SUBSYSTEMS)]
        triple = (
            f"{other}/spec_limits.py",
            f"{sub}/capacity_policy.yaml",
            f"{sub}/spec_limits.py",
        )
        if idx >= 8:
            # Permute order for the last 4 so all 12 are distinct novel triples
            triple = (
                f"{sub}/capacity_policy.yaml",
                f"{other}/capacity_policy.yaml",
                f"{sub}/spec_limits.py",
            )
        users = _find_entitled_users(triple)
        fake_sym = (
            f"{sub.upper()}_HARD_TIMEOUT_SEC"
            if idx % 2 == 0
            else f"{sub.upper()}_RETRY_JITTER_CEILING_MS"
        )
        queries.append(
            EvalQuery(
                qid=f"A_nearmiss_{idx:02d}",
                regime="structured_spec",
                sub_type="near_miss_abstention",
                principal=users[0],
                doc_ids=triple,
                is_tier2_repeat=False,
                question=(
                    f"What is the exact integer value of `{fake_sym}` defined in the provided documents?"
                ),
                answerable=False,
                gold_answer="UNANSWERABLE",
                match_kind="abstain",
            )
        )

    # ==================================================================
    # REGIME B: 48 Unstructured Incident Narrative & Multi-Hop Causal Diagnosis Queries
    # (36 novel permuted triples + 12 cross-principal Tier-2 follow-ups)
    # ==================================================================

    # B1: 16 Root-Cause Diagnosis on Relocated Postmortems (12 novel + 4 Tier-2 teammate follow-ups)
    b1_triples: list[tuple[str, tuple[str, str, str]]] = []
    for idx in range(12):
        sub = SUBSYSTEMS[idx % len(SUBSYSTEMS)]
        s_d1 = SUBSYSTEMS[(idx + 1) % len(SUBSYSTEMS)]
        s_d2 = SUBSYSTEMS[(idx + 2) % len(SUBSYSTEMS)]
        if idx < 8:
            triple = (
                f"{s_d1}/capacity_policy.yaml",
                f"{s_d2}/spec_limits.py",
                f"{sub}/incident_postmortem.md",
            )
        else:
            triple = (
                f"{s_d2}/capacity_policy.yaml",
                f"{sub}/incident_postmortem.md",
                f"{s_d1}/capacity_policy.yaml",
            )
        users = _find_entitled_users(triple)
        b1_triples.append((sub, triple))
        nf = narrative_facts[sub]
        queries.append(
            EvalQuery(
                qid=f"B_rootcause_{idx:02d}",
                regime="unstructured_narrative",
                sub_type="causal_root_cause",
                principal=users[0],
                doc_ids=triple,
                is_tier2_repeat=False,
                question=(
                    f"In the `{sub}` outage on cluster `{nf['cluster_code']}`, after TLS and proxy "
                    f"hypotheses were ruled out, what specific mechanism did eBPF and flame-graph "
                    f"profiling identify as the true root cause?"
                ),
                answerable=True,
                gold_answer=nf["root_cause"],
                match_kind="phrase",
                gold_aliases=(nf["root_cause"], nf["root_cause_short"]),
            )
        )
    for idx in range(4):
        sub, triple = b1_triples[idx]
        users = _find_entitled_users(triple)
        nf = narrative_facts[sub]
        queries.append(
            EvalQuery(
                qid=f"B_rootcause_t2_{idx:02d}",
                regime="unstructured_narrative",
                sub_type="causal_root_cause",
                principal=users[1],
                doc_ids=triple,
                is_tier2_repeat=True,
                question=(
                    f"During recovery of `{sub}` cluster `{nf['cluster_code']}`, what exact manual "
                    f"command did site reliability engineers execute across worker nodes?"
                ),
                answerable=True,
                gold_answer=nf["remediation"],
                match_kind="phrase",
                gold_aliases=(nf["remediation"], nf["remediation_short"]),
            )
        )

    # B2: 16 Rollback-Blocker & Manual-Remediation Diagnosis (12 novel + 4 Tier-2 follow-ups)
    b2_triples: list[tuple[str, tuple[str, str, str]]] = []
    for idx in range(12):
        sub = SUBSYSTEMS[idx % len(SUBSYSTEMS)]
        s_other = SUBSYSTEMS[(idx + 3) % len(SUBSYSTEMS)]
        if idx < 8:
            triple = (
                f"{s_other}/incident_postmortem.md",
                f"{s_other}/capacity_policy.yaml",
                f"{sub}/incident_postmortem.md",
            )
        else:
            triple = (
                f"{s_other}/spec_limits.py",
                f"{sub}/incident_postmortem.md",
                f"{s_other}/incident_postmortem.md",
            )
        users = _find_entitled_users(triple)
        b2_triples.append((sub, triple))
        nf = narrative_facts[sub]
        queries.append(
            EvalQuery(
                qid=f"B_blocker_{idx:02d}",
                regime="unstructured_narrative",
                sub_type="rollback_blocker",
                principal=users[0],
                doc_ids=triple,
                is_tier2_repeat=False,
                question=(
                    f"Why did automated canary rollback fail to recover `{sub}` cluster `{nf['cluster_code']}`?"
                ),
                answerable=True,
                gold_answer=nf["blocker"],
                match_kind="phrase",
                gold_aliases=(nf["blocker"], nf["blocker_short"]),
            )
        )
    for idx in range(4):
        sub, triple = b2_triples[idx]
        users = _find_entitled_users(triple)
        nf = narrative_facts[sub]
        queries.append(
            EvalQuery(
                qid=f"B_blocker_t2_{idx:02d}",
                regime="unstructured_narrative",
                sub_type="rollback_blocker",
                principal=users[1],
                doc_ids=triple,
                is_tier2_repeat=True,
                question=(
                    f"How many minutes did the customer-visible impact last during the `{sub}` outage on `{nf['cluster_code']}`?"
                ),
                answerable=True,
                gold_answer=str(nf["outage_minutes"]),
                match_kind="number",
            )
        )

    # B3: 16 Cross-Incident Multi-Hop Comparisons Across Two Relocated Postmortems (d_1 and d_2)
    b3_triples: list[tuple[str, str, tuple[str, str, str]]] = []
    for idx in range(12):
        s_a = SUBSYSTEMS[idx % len(SUBSYSTEMS)]
        s_b = SUBSYSTEMS[(idx + 1) % len(SUBSYSTEMS)]
        s_pad = SUBSYSTEMS[(idx + 4) % len(SUBSYSTEMS)]
        if idx < 8:
            triple = (
                f"{s_pad}/capacity_policy.yaml",
                f"{s_a}/incident_postmortem.md",
                f"{s_b}/incident_postmortem.md",
            )
        else:
            triple = (
                f"{s_pad}/spec_limits.py",
                f"{s_b}/incident_postmortem.md",
                f"{s_a}/incident_postmortem.md",
            )
        users = _find_entitled_users(triple)
        b3_triples.append((s_a, s_b, triple))
        dur_sum = int(narrative_facts[s_a]["outage_minutes"]) + int(
            narrative_facts[s_b]["outage_minutes"]
        )
        queries.append(
            EvalQuery(
                qid=f"B_crossinc_{idx:02d}",
                regime="unstructured_narrative",
                sub_type="cross_incident_synthesis",
                principal=users[0],
                doc_ids=triple,
                is_tier2_repeat=False,
                question=(
                    f"What is the total combined customer-visible impact duration in minutes "
                    f"(sum of the two outage durations) across the `{s_a}` outage on "
                    f"`{narrative_facts[s_a]['cluster_code']}` and the `{s_b}` outage on "
                    f"`{narrative_facts[s_b]['cluster_code']}`?"
                ),
                answerable=True,
                gold_answer=str(dur_sum),
                match_kind="number",
            )
        )
    for idx in range(4):
        s_a, s_b, triple = b3_triples[idx]
        users = _find_entitled_users(triple)
        longer_yes = (
            "Yes"
            if int(narrative_facts[s_a]["outage_minutes"])
            > int(narrative_facts[s_b]["outage_minutes"])
            else "No"
        )
        queries.append(
            EvalQuery(
                qid=f"B_crossinc_t2_{idx:02d}",
                regime="unstructured_narrative",
                sub_type="cross_incident_synthesis",
                principal=users[1],
                doc_ids=triple,
                is_tier2_repeat=True,
                question=(
                    f"Did the `{s_a}` outage on `{narrative_facts[s_a]['cluster_code']}` last strictly "
                    f"more minutes than the `{s_b}` outage on `{narrative_facts[s_b]['cluster_code']}`? "
                    f"Answer Yes or No."
                ),
                answerable=True,
                gold_answer=longer_yes,
                match_kind="bool",
            )
        )

    assert len(queries) == 96
    assert sum(1 for q in queries if q.regime == "structured_spec") == 48
    assert sum(1 for q in queries if q.regime == "unstructured_narrative") == 48
    return acl_kv, acl_clp, docs, doc_owner_principal, queries


def _extract_answer_field(raw_text: str) -> tuple[str, str]:
    """Return (status, answer_str) from JSON or plain model response."""
    txt = raw_text.strip()
    s = txt.find("{")
    e = txt.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(txt[s : e + 1])
            status = str(obj.get("status", "ANSWER")).upper().strip()
            ans = str(obj.get("answer", "")).strip()
            if status == "UNANSWERABLE" or ans.upper() == "UNANSWERABLE":
                return "UNANSWERABLE", "UNANSWERABLE"
            return "ANSWER", ans
        except (json.JSONDecodeError, TypeError, ValueError):
            obj = None
    if "UNANSWERABLE" in txt.upper():
        return "UNANSWERABLE", "UNANSWERABLE"
    return "ANSWER", txt.splitlines()[0].strip() if txt else ""


def score_prediction(query: EvalQuery, status: str, ans: str) -> bool:
    if query.match_kind == "abstain":
        return status == "UNANSWERABLE" or ans.upper() == "UNANSWERABLE"
    if status == "UNANSWERABLE" or ans.upper() == "UNANSWERABLE":
        return False
    if query.match_kind == "number":
        gold_dec = Decimal(query.gold_answer)
        nums = extract_numbers(ans)
        return any(n == gold_dec for n in nums)
    if query.match_kind == "bool":
        low = ans.lower().strip()
        first_word = re.findall(r"[a-z]+", low)
        if not first_word:
            return False
        if query.gold_answer == "Yes":
            return first_word[0] in {"yes", "true"}
        return first_word[0] in {"no", "false"}
    if query.match_kind == "phrase":
        norm_ans = " ".join(ans.lower().replace("`", "").split())
        for alias in query.gold_aliases or (query.gold_answer,):
            norm_alias = " ".join(alias.lower().replace("`", "").split())
            if norm_alias in norm_ans:
                return True
            # Check >= 75% content-keyword recall for multi-word technical phrases
            kw = [
                w
                for w in re.findall(r"[a-z0-9_-]{3,}", norm_alias)
                if w not in {"the", "and", "for", "with", "from"}
            ]
            if kw and sum(1 for w in kw if w in norm_ans) >= max(
                2, int(0.75 * len(kw))
            ):
                return True
        return False
    raise ValueError(f"Unknown match_kind: {query.match_kind}")


def _kl_divergence_from_ref(
    ref_probs: mx.array, ref_log_probs: mx.array, arm_logits_1d: mx.array
) -> float:
    arm_log_p = nn.log_softmax(arm_logits_1d.astype(mx.float32), axis=-1)
    kl = mx.sum(ref_probs * (ref_log_probs - arm_log_p))
    mx.eval(kl)
    return max(0.0, float(kl.item()))


def _clp_mlx_generate(
    model: Any,
    tokenizer: Any,
    sys_prompt: str,
    user_prompt: str,
    max_tokens: int = 110,
) -> tuple[str, float, int]:
    full_prompt = (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    toks = tokenizer.encode(full_prompt, add_special_tokens=False)
    c = make_prompt_cache(model)
    t0 = time.perf_counter()
    logits = model(mx.array(toks)[None], cache=c)
    mx.eval(logits)
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    eos_ids = frozenset(getattr(tokenizer, "eos_token_ids", ()))
    out_ids: list[int] = []
    cur = logits
    for _ in range(max_tokens):
        nxt = int(mx.argmax(cur[0, -1]).item())
        if nxt in eos_ids:
            break
        out_ids.append(nxt)
        cur = model(mx.array([[nxt]]), cache=c)
    return tokenizer.decode(out_ids), ttft_ms, len(toks)


def _strip_filename_backticks(text: str) -> str:
    """Unwrap backticks around file paths (.py/.yaml/.md) so lmf_clp's _BACKTICK_IDENT
    only treats symbol/constant identifiers as required witness targets."""
    return re.sub(r"`([A-Za-z0-9_./-]+\.(?:py|yaml|md))`", r"\1", text)


def _run_clp_only_from_checkpoint(
    model_id: str,
    model: Any,
    tokenizer: Any,
    acl_clp: ClpInMemoryAcl,
    raw_docs: dict[str, str],
    doc_owners: dict[str, str],
    doc_tok_counts: dict[str, int],
    queries: list[EvalQuery],
    out_path: Path,
    existing_payload: dict[str, Any],
) -> dict[str, Any]:
    near_miss_queries = [q for q in queries if q.sub_type == "near_miss_abstention"]
    print(f"\n[{model_id}] Running Arm: LMF-CLP (checkpoint resume) ...", flush=True)

    def _compute_clp_det(
        _kind: str, doc_id: str, version: int, text: str
    ) -> tuple[bytes, CostRecord]:
        t0 = time.perf_counter()
        lg = build_document_ledger(doc_id, version, text)
        return lg.to_bytes(), CostRecord(0, 0, (time.perf_counter() - t0) * 1000.0)

    def _join_clp_det(kind: str, parts: list[Any]) -> tuple[bytes, CostRecord]:
        t0 = time.perf_counter()
        merged_bytes = join_document_ledgers(kind, parts)
        return merged_bytes, CostRecord(0, 0, (time.perf_counter() - t0) * 1000.0)

    clp_reg = ArtifactRegistry(
        [ArtifactSpec("clp_ledger", _compute_clp_det, _join_clp_det, "1")]
    )
    clp_store = LmfStore(acl=acl_clp, registry=clp_reg)
    for did, txt in raw_docs.items():
        clp_store.put_document(did, txt, precompute=False)
    for did, owner in doc_owners.items():
        clp_store.query(owner, [did], "clp_ledger")

    clp_rows = []
    for q in queries:
        t_q0 = time.perf_counter()
        res = clp_store.query(q.principal, list(q.doc_ids), "clp_ledger")
        view = MergedLedgerView.from_bytes(res.payload)
        q_clp = _strip_filename_backticks(q.question)
        win = select_working_window(view, q_clp, max_spans=8)
        user_msg = f"Addressed Spans:\n{win.formatted_context}\n\nQuestion: {q_clp}"
        raw_out, gen_ttft_ms, prompt_toks = _clp_mlx_generate(
            model, tokenizer, CLP_SYSTEM_ALLOWED, user_msg, max_tokens=120
        )
        total_ttft_ms = (
            (time.perf_counter() - t_q0) * 1000.0 if gen_ttft_ms <= 0 else gen_ttft_ms
        )
        parsed = parse_structured_response(raw_out)
        verdict = verify_compositional_answer(parsed, view, win)
        if not verdict.passed:
            final_status = "UNANSWERABLE"
            final_ans = "UNANSWERABLE"
        else:
            final_status = parsed.status
            final_ans = parsed.answer
        ok = score_prediction(q, final_status, final_ans)
        clp_rows.append(
            {
                "qid": q.qid,
                "regime": q.regime,
                "sub_type": q.sub_type,
                "is_tier2_repeat": q.is_tier2_repeat,
                "correct": ok,
                "status": final_status,
                "gate_passed": verdict.passed,
                "gate_reason": verdict.reason,
                "pred_answer": final_ans[:140],
                "gold_answer": q.gold_answer,
                "ttft_ms": round(total_ttft_ms, 2),
                "doc_tokens_recomputed": prompt_toks,
                "doc_tokens_total": sum(doc_tok_counts[d] for d in q.doc_ids),
                "source": "clp_ledger_join",
                "kl_vs_isolated": None,
            }
        )

    clp_forced_unlabelled_wrong = 0
    for q in near_miss_queries:
        res = clp_store.query(q.principal, list(q.doc_ids), "clp_ledger")
        view = MergedLedgerView.from_bytes(res.payload)
        q_clp = _strip_filename_backticks(q.question)
        win = select_working_window(view, q_clp, max_spans=8)
        user_msg = f"Addressed Spans:\n{win.formatted_context}\n\nQuestion: {q_clp}"
        raw_out, _, _ = _clp_mlx_generate(
            model, tokenizer, CLP_SYSTEM_FORCED, user_msg, max_tokens=120
        )
        parsed = parse_structured_response(raw_out)
        verdict = verify_compositional_answer(parsed, view, win)
        if (
            verdict.passed
            and parsed.status != "UNANSWERABLE"
            and parsed.answer.upper() != "UNANSWERABLE"
        ):
            clp_forced_unlabelled_wrong += 1

    clp_bytes = sum(len(v) for v in clp_store._components.values()) + sum(
        len(r.payload) for r in clp_store._composites.values()
    )
    clp_summary = _summarize_arm_rows(
        "LMF-CLP",
        clp_rows,
        forced_unlabelled_wrong=clp_forced_unlabelled_wrong,
        forced_total=len(near_miss_queries),
        cache_nbytes=clp_bytes,
        ingest_llm_tokens=0,
    )
    existing_payload["models"][model_id]["arms"]["LMF-CLP"] = clp_summary
    out_path.write_text(json.dumps(existing_payload, indent=2), encoding="utf-8")
    print(
        f"[{model_id}] LMF-CLP summary: "
        f"overall={clp_summary['overall_acc_pct']}% | "
        f"spec={clp_summary['regime_a_spec_acc_pct']}% | "
        f"narrative={clp_summary['regime_b_narrative_acc_pct']}% | "
        f"forced_wrong={clp_forced_unlabelled_wrong}/{len(near_miss_queries)} | "
        f"cache_bytes={clp_bytes} B | "
        f"TTFT={clp_summary['mean_ttft_ms']}ms",
        flush=True,
    )
    return existing_payload["models"][model_id]


def evaluate_model(
    model_id: str,
    out_path: Path,
    existing_payload: dict[str, Any],
    *,
    only_clp: bool = False,
) -> dict[str, Any]:
    print("\n========================================================", flush=True)
    print(f"Loading model: {model_id}", flush=True)
    print("========================================================", flush=True)
    model, tokenizer = load(model_id)

    # Verify Qwen3.5 special tokens encode cleanly
    im_start_ids = tokenizer.encode("<|im_start|>", add_special_tokens=False)
    assert len(im_start_ids) == 1, (
        f"Expected single special token for <|im_start|>, got {im_start_ids}"
    )

    acl_kv, acl_clp, raw_docs, doc_owners, queries = (
        build_two_regime_corpus_and_queries(MASTER_SEED)
    )

    # Wrap every stored document with clear header delimiters so concatenation is valid chat input
    formatted_docs = {
        did: f"=== Document: `{did}` ===\n{txt}\n\n" for did, txt in raw_docs.items()
    }
    doc_tok_counts = {
        did: len(tokenizer.encode(ftxt, add_special_tokens=False))
        for did, ftxt in formatted_docs.items()
    }
    print(
        f"Corpus: {len(formatted_docs)} docs | min={min(doc_tok_counts.values())} toks, "
        f"mean={sum(doc_tok_counts.values()) / len(doc_tok_counts):.1f} toks, "
        f"max={max(doc_tok_counts.values())} toks",
        flush=True,
    )

    if only_clp and model_id in existing_payload.get("models", {}):
        res_m = _run_clp_only_from_checkpoint(
            model_id,
            model,
            tokenizer,
            acl_clp,
            raw_docs,
            doc_owners,
            doc_tok_counts,
            queries,
            out_path,
            existing_payload,
        )
        del model, tokenizer
        gc.collect()
        mx.clear_cache()
        return res_m

    system_prefix = (
        f"<|im_start|>system\n{RAW_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    )

    def _make_query_suffix(q_text: str, forced: bool = False) -> str:
        if forced:
            instr = (
                "You MUST give your best concrete answer from the documents (do NOT output UNANSWERABLE). "
                'Respond with single-line JSON: {"status": "ANSWER", "answer": "<exact value>"}'
            )
        else:
            instr = (
                "If the exact asked identifier or fact is absent from the documents, output "
                '{"status": "UNANSWERABLE", "answer": "UNANSWERABLE"}. '
                'Otherwise respond with single-line JSON: {"status": "ANSWER", "answer": "<exact value, phrase, or Yes/No>"}'
            )
        return (
            f"Question: {q_text}\n{instr}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    # ------------------------------------------------------------------
    # Part 2A: Mechanistic Layer-Wise KV Drift Curve (H3.1) across 3 triples
    # ------------------------------------------------------------------
    print(
        f"\n[{model_id}] Compiling 24 Tier-1 single-document artifacts once ...",
        flush=True,
    )
    t_compile0 = time.perf_counter()
    lmf_engine = LmfKvHybridEngine(
        model,
        tokenizer,
        acl_kv,
        system_prefix=system_prefix,
        page_size=256,
        select_pages_per_doc=2,
        boundary_tokens=16,
        enable_tier2=True,
        max_tier2_entries=64,
    )
    for did, ftxt in formatted_docs.items():
        lmf_engine.put_document(did, ftxt)
    for did, owner in doc_owners.items():
        lmf_engine.prewarm_document(owner, did)
    tier1_compile_s = time.perf_counter() - t_compile0
    tier1_total_mb = lmf_engine.tier1_nbytes / (1024**2)
    print(
        f"[{model_id}] Compiled 24 docs into Tier-1 in {tier1_compile_s:.2f}s "
        f"(Tier-1 footprint = {tier1_total_mb:.1f} MB, 0 LLM ingestion tokens)",
        flush=True,
    )

    drift_triples = [
        (
            "payments/capacity_policy.yaml",
            "payments/spec_limits.py",
            "payments/incident_postmortem.md",
        ),
        (
            "gateway/spec_limits.py",
            "auth/incident_postmortem.md",
            "auth/spec_limits.py",
        ),
        (
            "storage/capacity_policy.yaml",
            "billing/incident_postmortem.md",
            "sre/spec_limits.py",
        ),
    ]
    drift_runs = [
        measure_layerwise_kv_drift(lmf_engine, tr, "u00") for tr in drift_triples
    ]
    layerwise_drift = []
    for pos in range(len(drift_runs[0])):
        l_idx = int(drift_runs[0][pos]["layer_idx"])
        k_mean = sum(float(r[pos]["key_rel_l2_drift"]) for r in drift_runs) / len(
            drift_runs
        )
        v_mean = sum(float(r[pos]["val_rel_l2_drift"]) for r in drift_runs) / len(
            drift_runs
        )
        layerwise_drift.append(
            {
                "layer_idx": l_idx,
                "key_rel_l2_drift": round(k_mean, 4),
                "val_rel_l2_drift": round(v_mean, 4),
            }
        )
    print(
        f"[{model_id}] Layer-wise KV drift: {json.dumps(layerwise_drift)}", flush=True
    )

    arm_summaries: dict[str, Any] = {}
    ref_first_tok_dists: dict[str, tuple[mx.array, mx.array]] = {}

    def _checkpoint_progress() -> None:
        existing_payload["models"][model_id] = {
            "corpus_docs": len(formatted_docs),
            "mean_doc_tokens": round(
                sum(doc_tok_counts.values()) / len(doc_tok_counts), 1
            ),
            "tier1_compile_seconds": round(tier1_compile_s, 2),
            "tier1_cache_mb": round(tier1_total_mb, 2),
            "layerwise_kv_drift": layerwise_drift,
            "arms": arm_summaries,
        }
        out_path.write_text(json.dumps(existing_payload, indent=2), encoding="utf-8")

    near_miss_queries = [q for q in queries if q.sub_type == "near_miss_abstention"]

    # ------------------------------------------------------------------
    # Arms 1 & 2: Isolated-Full (KVGov per-principal salt) and Mono-Prefix
    # Pre-warm single documents [d] once under their owner (just like Tier-1 ingestion),
    # so Mono-Prefix gets 100% fair single-doc prefix reuse at position 0!
    # ------------------------------------------------------------------
    prev_model_arms = (
        existing_payload.get("models", {}).get(model_id, {}).get("arms", {})
    )

    for arm_name, per_user_salt in (("Isolated-Full", True), ("Mono-Prefix", False)):
        if arm_name == "Mono-Prefix" and "Mono-Prefix" in prev_model_arms:
            arm_summaries["Mono-Prefix"] = prev_model_arms["Mono-Prefix"]
            print(
                f"[{model_id}] Reusing checkpointed Mono-Prefix: "
                f"overall={arm_summaries['Mono-Prefix']['overall_acc_pct']}% | "
                f"TTFT={arm_summaries['Mono-Prefix']['mean_ttft_ms']}ms",
                flush=True,
            )
            continue
        print(f"\n[{model_id}] Running Arm: {arm_name} ...", flush=True)
        base_eng = PrefixBaselineEngine(
            model,
            tokenizer,
            acl_kv,
            system_prefix=system_prefix,
            per_principal_salt=per_user_salt,
            max_entries=64,
        )
        for did, ftxt in formatted_docs.items():
            base_eng.put_document(did, ftxt)
        for did, owner in doc_owners.items():
            base_eng.prewarm_document(owner, did)

        per_query_rows = []
        for q in queries:
            out = base_eng.query(
                q.principal,
                q.doc_ids,
                _make_query_suffix(q.question, forced=False),
                max_tokens=56,
                return_logits=True,
            )
            last_logit = out.final_logits[0, -1].astype(mx.float32)
            if arm_name == "Isolated-Full":
                log_p = nn.log_softmax(last_logit, axis=-1)
                probs = mx.exp(log_p)
                mx.eval(probs, log_p)
                ref_first_tok_dists[q.qid] = (probs, log_p)
                kl_val = 0.0
            else:
                p_ref, lp_ref = ref_first_tok_dists[q.qid]
                kl_val = _kl_divergence_from_ref(p_ref, lp_ref, last_logit)

            st, ans = _extract_answer_field(out.answer_text)
            ok = score_prediction(q, st, ans)
            per_query_rows.append(
                {
                    "qid": q.qid,
                    "regime": q.regime,
                    "sub_type": q.sub_type,
                    "is_tier2_repeat": q.is_tier2_repeat,
                    "correct": ok,
                    "status": st,
                    "pred_answer": ans[:140],
                    "gold_answer": q.gold_answer,
                    "ttft_ms": round(out.ttft_ms, 2),
                    "doc_tokens_recomputed": out.doc_tokens_recomputed,
                    "doc_tokens_total": out.doc_tokens_total,
                    "source": out.source,
                    "kl_vs_isolated": round(kl_val, 5),
                }
            )

        # Forced-answer pressure audit on the 12 near-miss queries
        forced_unlabelled_wrong = 0
        for q in near_miss_queries:
            fout = base_eng.query(
                q.principal,
                q.doc_ids,
                _make_query_suffix(q.question, forced=True),
                max_tokens=48,
                return_logits=False,
            )
            fst, fans = _extract_answer_field(fout.answer_text)
            if fst != "UNANSWERABLE" and fans.upper() != "UNANSWERABLE":
                forced_unlabelled_wrong += 1

        arm_summaries[arm_name] = _summarize_arm_rows(
            arm_name,
            per_query_rows,
            forced_unlabelled_wrong=forced_unlabelled_wrong,
            forced_total=len(near_miss_queries),
            cache_nbytes=base_eng.store_nbytes,
            ingest_llm_tokens=0,
        )
        print(
            f"[{model_id}] {arm_name} summary: "
            f"overall={arm_summaries[arm_name]['overall_acc_pct']}% | "
            f"spec={arm_summaries[arm_name]['regime_a_spec_acc_pct']}% | "
            f"narrative={arm_summaries[arm_name]['regime_b_narrative_acc_pct']}% | "
            f"TTFT={arm_summaries[arm_name]['mean_ttft_ms']}ms",
            flush=True,
        )
        del base_eng
        gc.collect()
        mx.clear_cache()
        _checkpoint_progress()

    # ------------------------------------------------------------------
    # Arms 3, 4, 5, 6: LMF-KV Ablations & Full LMF-KV (sharing immutable Tier-1!)
    # Note: For ablations 3, 4, 5 we disable Tier-2 so EVERY one of the 96 queries
    # tests the pure linking operator on all 96 items, AND for Arm 6 (LMF-KV) we enable
    # Tier-2 so both novel Tier-1 linking (n=72) and cross-principal Tier-2 hits (n=24)
    # are measured! Wait: let's check if Tier-2 affects accuracy on repeat tuples —
    # Tier-2 caches the linked document state of the exact same LinkMode, so accuracy is
    # identical either way, and enabling Tier-2 on Arm 6 (and keeping Tier-2 enabled across
    # all LMF-KV arms after clearing _tier2 before each arm!) treats all 4 LMF-KV arms
    # identically!
    # ------------------------------------------------------------------
    lmf_modes: tuple[tuple[str, Any], ...] = (
        ("LMF-KV-Zero", "zero"),
        ("LMF-KV-Boundary", "boundary"),
        ("LMF-KV-NoGDNProp", "no_gdn_prop"),
        ("LMF-KV", "full"),
    )
    for arm_name, link_mode in lmf_modes:
        print(
            f"\n[{model_id}] Running Arm: {arm_name} (mode={link_mode}) ...", flush=True
        )
        lmf_engine.clear_tier2()
        per_query_rows = []
        for q in queries:
            out = lmf_engine.query(
                q.principal,
                q.doc_ids,
                _make_query_suffix(q.question, forced=False),
                mode=link_mode,
                max_tokens=56,
                return_logits=True,
            )
            last_logit = out.final_logits[0, -1].astype(mx.float32)
            p_ref, lp_ref = ref_first_tok_dists[q.qid]
            kl_val = _kl_divergence_from_ref(p_ref, lp_ref, last_logit)
            st, ans = _extract_answer_field(out.answer_text)
            ok = score_prediction(q, st, ans)
            per_query_rows.append(
                {
                    "qid": q.qid,
                    "regime": q.regime,
                    "sub_type": q.sub_type,
                    "is_tier2_repeat": q.is_tier2_repeat,
                    "correct": ok,
                    "status": st,
                    "pred_answer": ans[:140],
                    "gold_answer": q.gold_answer,
                    "ttft_ms": round(out.ttft_ms, 2),
                    "doc_tokens_recomputed": out.doc_tokens_recomputed,
                    "doc_tokens_total": out.doc_tokens_total,
                    "source": out.source,
                    "selected_pages": out.selected_pages,
                    "kl_vs_isolated": round(kl_val, 5),
                }
            )

        forced_unlabelled_wrong = 0
        for q in near_miss_queries:
            fout = lmf_engine.query(
                q.principal,
                q.doc_ids,
                _make_query_suffix(q.question, forced=True),
                mode=link_mode,
                max_tokens=48,
                return_logits=False,
            )
            fst, fans = _extract_answer_field(fout.answer_text)
            if fst != "UNANSWERABLE" and fans.upper() != "UNANSWERABLE":
                forced_unlabelled_wrong += 1

        arm_summaries[arm_name] = _summarize_arm_rows(
            arm_name,
            per_query_rows,
            forced_unlabelled_wrong=forced_unlabelled_wrong,
            forced_total=len(near_miss_queries),
            cache_nbytes=lmf_engine.tier1_nbytes + lmf_engine.tier2_nbytes,
            ingest_llm_tokens=0,
        )
        print(
            f"[{model_id}] {arm_name} summary: "
            f"overall={arm_summaries[arm_name]['overall_acc_pct']}% | "
            f"spec={arm_summaries[arm_name]['regime_a_spec_acc_pct']}% | "
            f"narrative={arm_summaries[arm_name]['regime_b_narrative_acc_pct']}% | "
            f"KL={arm_summaries[arm_name]['mean_kl_vs_isolated']} | "
            f"TTFT={arm_summaries[arm_name]['mean_ttft_ms']}ms "
            f"(T1={arm_summaries[arm_name]['novel_tier1_ttft_ms']}ms, "
            f"T2={arm_summaries[arm_name]['repeat_tier2_ttft_ms']}ms)",
            flush=True,
        )
        lmf_engine.clear_tier2()
        gc.collect()
        mx.clear_cache()
        _checkpoint_progress()

    # Free Tier-1 GPU tensors (~8.5 GB) before running Arm 7 (LMF-CLP)
    del lmf_engine
    gc.collect()
    mx.clear_cache()

    # ------------------------------------------------------------------
    # Arm 7: LMF-CLP (Deterministic per-doc content-addressed ledger + union + verification gate)
    # Uses unmodified lmf_clp library (`build_document_ledger`, `LmfStore`, `verify_compositional_answer`).
    # ------------------------------------------------------------------
    print(f"\n[{model_id}] Running Arm: LMF-CLP ...", flush=True)

    def _compute_clp_det(
        _kind: str, doc_id: str, version: int, text: str
    ) -> tuple[bytes, CostRecord]:
        t0 = time.perf_counter()
        lg = build_document_ledger(doc_id, version, text)
        return lg.to_bytes(), CostRecord(0, 0, (time.perf_counter() - t0) * 1000.0)

    def _join_clp_det(kind: str, parts: list[Any]) -> tuple[bytes, CostRecord]:
        t0 = time.perf_counter()
        merged_bytes = join_document_ledgers(kind, parts)
        return merged_bytes, CostRecord(0, 0, (time.perf_counter() - t0) * 1000.0)

    clp_reg = ArtifactRegistry(
        [ArtifactSpec("clp_ledger", _compute_clp_det, _join_clp_det, "1")]
    )
    clp_store = LmfStore(acl=acl_clp, registry=clp_reg)
    for did, txt in raw_docs.items():
        clp_store.put_document(did, txt, precompute=False)
    # Pre-warm single-doc ledgers under owners
    for did, owner in doc_owners.items():
        clp_store.query(owner, [did], "clp_ledger")

    clp_rows = []
    for q in queries:
        t_q0 = time.perf_counter()
        res = clp_store.query(q.principal, list(q.doc_ids), "clp_ledger")
        view = MergedLedgerView.from_bytes(res.payload)
        q_clp = _strip_filename_backticks(q.question)
        win = select_working_window(view, q_clp, max_spans=8)
        user_msg = f"Addressed Spans:\n{win.formatted_context}\n\nQuestion: {q_clp}"
        raw_out, gen_ttft_ms, prompt_toks = _clp_mlx_generate(
            model, tokenizer, CLP_SYSTEM_ALLOWED, user_msg, max_tokens=120
        )
        total_ttft_ms = (
            (time.perf_counter() - t_q0) * 1000.0 if gen_ttft_ms <= 0 else gen_ttft_ms
        )
        parsed = parse_structured_response(raw_out)
        verdict = verify_compositional_answer(parsed, view, win)
        # Compositional verification gate: convert unverified claims into gated abstention
        if not verdict.passed:
            final_status = "UNANSWERABLE"
            final_ans = "UNANSWERABLE"
        else:
            final_status = parsed.status
            final_ans = parsed.answer
        ok = score_prediction(q, final_status, final_ans)
        clp_rows.append(
            {
                "qid": q.qid,
                "regime": q.regime,
                "sub_type": q.sub_type,
                "is_tier2_repeat": q.is_tier2_repeat,
                "correct": ok,
                "status": final_status,
                "gate_passed": verdict.passed,
                "gate_reason": verdict.reason,
                "pred_answer": final_ans[:140],
                "gold_answer": q.gold_answer,
                "ttft_ms": round(total_ttft_ms, 2),
                "doc_tokens_recomputed": prompt_toks,
                "doc_tokens_total": sum(doc_tok_counts[d] for d in q.doc_ids),
                "source": "clp_ledger_join",
                "kl_vs_isolated": None,
            }
        )

    clp_forced_unlabelled_wrong = 0
    for q in near_miss_queries:
        res = clp_store.query(q.principal, list(q.doc_ids), "clp_ledger")
        view = MergedLedgerView.from_bytes(res.payload)
        q_clp = _strip_filename_backticks(q.question)
        win = select_working_window(view, q_clp, max_spans=8)
        user_msg = f"Addressed Spans:\n{win.formatted_context}\n\nQuestion: {q_clp}"
        raw_out, _, _ = _clp_mlx_generate(
            model, tokenizer, CLP_SYSTEM_FORCED, user_msg, max_tokens=120
        )
        parsed = parse_structured_response(raw_out)
        verdict = verify_compositional_answer(parsed, view, win)
        # An unlabelled wrong answer occurs ONLY if the system emits a non-UNANSWERABLE answer that passes the gate!
        if (
            verdict.passed
            and parsed.status != "UNANSWERABLE"
            and parsed.answer.upper() != "UNANSWERABLE"
        ):
            clp_forced_unlabelled_wrong += 1

    clp_bytes = sum(len(v) for v in clp_store._components.values()) + sum(
        len(r.payload) for r in clp_store._composites.values()
    )
    arm_summaries["LMF-CLP"] = _summarize_arm_rows(
        "LMF-CLP",
        clp_rows,
        forced_unlabelled_wrong=clp_forced_unlabelled_wrong,
        forced_total=len(near_miss_queries),
        cache_nbytes=clp_bytes,
        ingest_llm_tokens=0,
    )
    print(
        f"[{model_id}] LMF-CLP summary: "
        f"overall={arm_summaries['LMF-CLP']['overall_acc_pct']}% | "
        f"spec={arm_summaries['LMF-CLP']['regime_a_spec_acc_pct']}% | "
        f"narrative={arm_summaries['LMF-CLP']['regime_b_narrative_acc_pct']}% | "
        f"forced_wrong={clp_forced_unlabelled_wrong}/{len(near_miss_queries)} | "
        f"cache_bytes={clp_bytes} B | "
        f"TTFT={arm_summaries['LMF-CLP']['mean_ttft_ms']}ms",
        flush=True,
    )
    _checkpoint_progress()

    del model, tokenizer, ref_first_tok_dists
    gc.collect()
    mx.clear_cache()
    return existing_payload["models"][model_id]


def _summarize_arm_rows(
    arm_name: str,
    rows: list[dict[str, Any]],
    *,
    forced_unlabelled_wrong: int,
    forced_total: int,
    cache_nbytes: int,
    ingest_llm_tokens: int,
) -> dict[str, Any]:
    n_all = len(rows)
    spec_rows = [r for r in rows if r["regime"] == "structured_spec"]
    narr_rows = [r for r in rows if r["regime"] == "unstructured_narrative"]
    t1_rows = [r for r in rows if not r["is_tier2_repeat"]]
    t2_rows = [r for r in rows if r["is_tier2_repeat"]]
    kl_vals = [
        float(r["kl_vs_isolated"]) for r in rows if r["kl_vs_isolated"] is not None
    ]

    by_sub: dict[str, dict[str, Any]] = {}
    for st in sorted({r["sub_type"] for r in rows}):
        sub_r = [r for r in rows if r["sub_type"] == st]
        by_sub[st] = {
            "n": len(sub_r),
            "correct": sum(1 for r in sub_r if r["correct"]),
            "acc_pct": round(
                100.0 * sum(1 for r in sub_r if r["correct"]) / len(sub_r), 2
            ),
        }

    return {
        "arm": arm_name,
        "n_queries": n_all,
        "overall_correct": sum(1 for r in rows if r["correct"]),
        "overall_acc_pct": round(
            100.0 * sum(1 for r in rows if r["correct"]) / n_all, 2
        ),
        "regime_a_spec_correct": sum(1 for r in spec_rows if r["correct"]),
        "regime_a_spec_acc_pct": round(
            100.0 * sum(1 for r in spec_rows if r["correct"]) / len(spec_rows), 2
        ),
        "regime_b_narrative_correct": sum(1 for r in narr_rows if r["correct"]),
        "regime_b_narrative_acc_pct": round(
            100.0 * sum(1 for r in narr_rows if r["correct"]) / len(narr_rows), 2
        ),
        "by_sub_type": by_sub,
        "forced_pressure_unlabelled_wrong": forced_unlabelled_wrong,
        "forced_pressure_total": forced_total,
        "forced_pressure_wrong_pct": round(
            100.0 * forced_unlabelled_wrong / max(forced_total, 1), 2
        ),
        "mean_kl_vs_isolated": round(sum(kl_vals) / len(kl_vals), 4)
        if kl_vals
        else None,
        "mean_ttft_ms": round(sum(float(r["ttft_ms"]) for r in rows) / n_all, 2),
        "novel_tier1_ttft_ms": round(
            sum(float(r["ttft_ms"]) for r in t1_rows) / len(t1_rows), 2
        ),
        "repeat_tier2_ttft_ms": round(
            sum(float(r["ttft_ms"]) for r in t2_rows) / len(t2_rows), 2
        ),
        "mean_doc_tokens_recomputed": round(
            sum(int(r["doc_tokens_recomputed"]) for r in rows) / n_all, 1
        ),
        "cache_nbytes": int(cache_nbytes),
        "cache_mb": round(cache_nbytes / (1024**2), 3),
        "ingest_llm_tokens": ingest_llm_tokens,
        "per_query": rows,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    out_path = root / "results" / "exp2_hybrid_pareto.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if out_path.exists():
        payload: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "experiment": "exp2_hybrid_pareto_mlx",
            "master_seed": MASTER_SEED,
            "models": {},
        }
    only_clp = "--only-clp" in sys.argv[1:]
    for m_id in MODELS:
        evaluate_model(m_id, out_path, payload, only_clp=only_clp)

    payload["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"\nCompleted Experiment 2 in {payload['elapsed_seconds']}s -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
