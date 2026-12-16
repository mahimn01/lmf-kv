"""LMF-KV: Modular Hybrid KV and Compressed Affine GatedDeltaNet Composition."""

from .acl import (
    AclChange,
    AclProvider,
    Clock,
    InMemoryAcl,
    LeaseAuthorizer,
    ManualClock,
    MonotonicClock,
    Refused,
)

try:
    from .engine import (
        EngineStats,
        LinkMode,
        LmfKvHybridEngine,
        PrefixBaselineEngine,
        QueryOutcome,
        StoredDocument,
        measure_layerwise_kv_drift,
        measure_spatial_and_layerwise_kv_drift,
    )
    from .hybrid_ops import (
        CompiledDocumentArtifact,
        CompiledHybridPage,
        CompressedGdnPage,
        GdnStorageMode,
        advance_page_gdn,
        apply_affine_gdn_step,
        compose_affine_gdn_span,
        rope_shift_keys,
    )
    from .page_pool import PAGE_SIZE, CowPagedKvPool, PhysicalKvPage, SequenceBranch
except ImportError:  # Linux/CUDA environments without Apple MLX
    pass

__all__ = [
    "PAGE_SIZE",
    "AclChange",
    "AclProvider",
    "Clock",
    "CompiledDocumentArtifact",
    "CompiledHybridPage",
    "CompressedGdnPage",
    "CowPagedKvPool",
    "EngineStats",
    "GdnStorageMode",
    "InMemoryAcl",
    "LeaseAuthorizer",
    "LinkMode",
    "LmfKvHybridEngine",
    "ManualClock",
    "MonotonicClock",
    "PhysicalKvPage",
    "PrefixBaselineEngine",
    "QueryOutcome",
    "Refused",
    "SequenceBranch",
    "StoredDocument",
    "advance_page_gdn",
    "apply_affine_gdn_step",
    "compose_affine_gdn_span",
    "measure_layerwise_kv_drift",
    "measure_spatial_and_layerwise_kv_drift",
    "rope_shift_keys",
]
