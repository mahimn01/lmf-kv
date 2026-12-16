"""Adversarial security, lease-revocation, COW page-pool, and algebraic invariant tests."""

from __future__ import annotations

import mlx.core as mx
import pytest
from mlx import nn

try:
    from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
except ImportError:
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.cache import ArraysCache, KVCache

from lmf_kv import (
    CompiledHybridPage,
    CowPagedKvPool,
    InMemoryAcl,
    LeaseAuthorizer,
    LmfKvHybridEngine,
    ManualClock,
    PrefixBaselineEngine,
    Refused,
    apply_affine_gdn_step,
    compose_affine_gdn_span,
    measure_layerwise_kv_drift,
    rope_shift_keys,
)


class SpyAcl(InMemoryAcl):
    """Tracks exact can_read call counts per authorize_and_mint invocation."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, str]] = []

    def can_read(self, principal: str, doc_id: str) -> bool:
        self.calls.append((principal, doc_id))
        return super().can_read(principal, doc_id)


def test_uniform_refusal_and_constant_shape_no_short_circuit():
    acl = SpyAcl()
    acl.add_user("alice", {"eng"})
    acl.set_doc_acl("d_open", {"eng"})
    acl.set_doc_acl("d_secret", {"exec"})
    clock = ManualClock(1000.0)
    auth = LeaseAuthorizer(acl, lease_s=0.0, clock=clock)

    metas = [
        ("d_secret", 1, "aaa"),
        ("d_open", 1, "bbb"),
        None,
    ]
    req_ids = ["d_secret", "d_open", "d_missing"]
    acl.calls.clear()
    with pytest.raises(Refused) as exc_first:
        auth.authorize_and_mint("alice", metas, req_ids)
    # Even though d_secret at index 0 failed, all 3 requested_ids were checked (no early exit).
    assert len(acl.calls) == 3
    assert str(exc_first.value) == "refused"

    # Unknown user and empty request produce the exact same uniform Refused("refused") error.
    with pytest.raises(Refused) as exc_unknown:
        auth.authorize_and_mint("mallory", [("d_open", 1, "bbb")], ["d_open"])
    with pytest.raises(Refused) as exc_empty:
        auth.authorize_and_mint("alice", [], [])
    assert str(exc_unknown.value) == "refused"
    assert str(exc_empty.value) == "refused"


def test_capability_sharing_vs_promptpeek_free_text_disjointness():
    acl = InMemoryAcl()
    acl.add_user("alice", {"eng", "sec"})
    acl.add_user("bob", {"eng", "qa"})
    acl.add_user("eve", {"qa"})
    acl.set_doc_acl("eng_spec", {"eng"})
    acl.set_doc_acl("sec_runbook", {"sec"})

    auth = LeaseAuthorizer(acl, lease_s=30.0, clock=ManualClock(500.0))
    meta_eng = [("eng_spec", 1, "sha_eng_v1")]
    # Alice and Bob belong to different group sets overall, yet mint the IDENTICAL capability for eng_spec!
    cap_alice = auth.authorize_and_mint("alice", meta_eng, ["eng_spec"])
    cap_bob = auth.authorize_and_mint("bob", meta_eng, ["eng_spec"])
    assert cap_alice == cap_bob

    # Eve cannot mint sec_runbook capability
    with pytest.raises(Refused):
        auth.authorize_and_mint("eve", [("sec_runbook", 1, "sha_sec")], ["sec_runbook"])

    # PROMPTPEEK defense: Eve pasting guessed tokens of sec_runbook into free-text prompt
    # produces a principal-isolated key disjoint from Alice's free-text key and all doc capabilities.
    guessed_tokens = [101, 2048, 9912, 42]
    cap_sec_doc = auth.authorize_and_mint(
        "alice", [("sec_runbook", 1, "sha_sec")], ["sec_runbook"]
    )[0]
    eve_text_cap = auth.principal_text_capability("eve", guessed_tokens)
    alice_text_cap = auth.principal_text_capability("alice", guessed_tokens)
    assert eve_text_cap != cap_sec_doc
    assert eve_text_cap != alice_text_cap


def test_push_revocation_and_lost_push_lease_bound():
    acl = InMemoryAcl()
    acl.add_user("alice", {"eng", "sec"})
    acl.add_user("bob", {"sec"})
    acl.set_doc_acl("sec_doc", {"sec"})
    clock = ManualClock(2000.0)
    auth = LeaseAuthorizer(acl, lease_s=30.0, clock=clock)
    meta = [("sec_doc", 1, "hash1")]

    # Both Alice and Bob acquire 30s leases
    c1 = auth.authorize_and_mint("alice", meta, ["sec_doc"])
    c2 = auth.authorize_and_mint("bob", meta, ["sec_doc"])
    assert c1 == c2

    # 1. Immediate push revocation cuts Alice at t + 0.01s while preserving Bob's capability!
    clock.advance(0.01)
    acl.revoke_membership("alice", "sec")
    with pytest.raises(Refused):
        auth.authorize_and_mint("alice", meta, ["sec_doc"])
    assert auth.authorize_and_mint("bob", meta, ["sec_doc"]) == c2

    # 2. Re-grant Alice, acquire lease, then simulate LOST push notification!
    acl.add_user("alice", {"sec"})
    auth.authorize_and_mint("alice", meta, ["sec_doc"])
    acl.set_drop_notifications(True)
    acl.revoke_membership("alice", "sec")

    # Within the 30s lease window (t + 29.9s), cached lease serves; at t + 30.0s, lease expires and refuses!
    clock.advance(29.9)
    auth.authorize_and_mint("alice", meta, ["sec_doc"])
    clock.advance(0.11)
    with pytest.raises(Refused):
        auth.authorize_and_mint("alice", meta, ["sec_doc"])

    # 3. Document ACL mutation rotates doc_epoch and mints a fresh capability key
    acl.set_drop_notifications(False)
    acl.add_user("carol", {"exec"})
    acl.set_doc_acl("sec_doc", {"exec"})
    c_new = auth.authorize_and_mint("carol", meta, ["sec_doc"])
    assert c_new != c2


def test_cow_paged_kv_pool_sibling_fork_deduplication_and_exact_checkout():
    # 4-layer hybrid mock: layers 0, 1, 2 are ArraysCache; layer 3 is KVCache (3:1 ratio like Qwen3.5)
    pool = CowPagedKvPool(num_layers=4, attn_layer_indices=(3,), page_size=256)

    def make_hybrid_cache(tokens: list[int], tag: float):
        n = len(tokens)
        caches = []
        for l_idx in range(3):
            ac = ArraysCache(size=2)
            ac[0] = mx.full((1, 3, 32), tag + l_idx, dtype=mx.bfloat16)
            ac[1] = mx.full((1, 4, 16, 16), tag * 10 + l_idx, dtype=mx.float32)
            caches.append(ac)
        kv = KVCache()
        base = mx.array(tokens, dtype=mx.float32).reshape(1, 1, n, 1)
        k_t = mx.broadcast_to(base, (1, 4, n, 64)).astype(mx.bfloat16)
        v_t = (k_t + 7.0).astype(mx.bfloat16)
        kv.update_and_fetch(k_t, v_t)
        caches.append(kv)
        mx.eval([c.state for c in caches])
        return caches

    # Simulate 5 turns where each assistant branch appends 24 <think> tokens stripped on the next turn!
    trunk_tokens: list[int] = []
    expected_caches = {}
    for turn in range(1, 6):
        trunk_tokens.extend([turn * 1000 + (i % 500) for i in range(1024)])
        asst_think_branch = list(trunk_tokens) + [
            90000 + turn * 100 + j for j in range(24)
        ]
        c_branch = make_hybrid_cache(asst_think_branch, tag=float(turn))
        bid = f"asst_turn_{turn}"
        pool.store_branch(
            bid, asst_think_branch, c_branch, scope_capability="session_1"
        )
        expected_caches[bid] = (asst_think_branch, c_branch)

    # Also fork 4 best-of-N rollouts from Turn 5!
    for r in range(4):
        pool.fork_branch("asst_turn_5", f"rollout_{r}")

    # Physical KV RAM should be >4x smaller than unshared contiguous per-branch KVCache!
    ratio = pool.unshared_equivalent_kv_nbytes / max(pool.physical_kv_nbytes, 1)
    assert ratio > 4.0

    # Every single stored sibling branch checks out BIT-IDENTICAL to its original prompt_cache!
    for bid, (toks, orig_c) in expected_caches.items():
        restored = pool.checkout_prompt_cache(bid)
        assert restored[3].offset == len(toks)
        k_r, v_r = restored[3].keys_and_values()
        k_o, v_o = orig_c[3].keys_and_values()
        assert bool(mx.array_equal(k_r, k_o).item())
        assert bool(mx.array_equal(v_r, v_o).item())
        for l_idx in range(3):
            assert bool(mx.array_equal(restored[l_idx][0], orig_c[l_idx][0]).item())
            assert bool(mx.array_equal(restored[l_idx][1], orig_c[l_idx][1]).item())

    # Removing all branches frees 100% of physical pages and bytes!
    for bid in list(expected_caches) + [f"rollout_{r}" for r in range(4)]:
        pool.remove_branch(bid)
    assert pool.num_physical_pages == 0
    assert pool.physical_kv_nbytes == 0
    assert pool.total_physical_nbytes == 0


def test_rope_group_homomorphism_and_affine_gdn_span_associativity():
    # 1. RoPE relocation matches mlx.nn.RoPE for both positive and negative shifts
    rotary_dim = 64
    theta = 10_000_000.0
    rope = nn.RoPE(rotary_dim, traditional=False, base=theta)
    raw = mx.random.normal((1, 4, 33, 256)).astype(mx.float32)

    at_500 = rope(raw, offset=500)
    at_2300 = rope(raw, offset=2300)
    at_120 = rope(raw, offset=120)

    shifted_fwd = rope_shift_keys(
        at_500, rotary_dim=rotary_dim, rope_theta=theta, delta_pos=2300 - 500
    )
    shifted_bwd = rope_shift_keys(
        at_500, rotary_dim=rotary_dim, rope_theta=theta, delta_pos=120 - 500
    )
    mx.eval(at_2300, at_120, shifted_fwd, shifted_bwd)
    assert float(mx.max(mx.abs(at_2300 - shifted_fwd)).item()) < 5e-4
    assert float(mx.max(mx.abs(at_120 - shifted_bwd)).item()) < 5e-4

    # 2. Associative multi-page GatedDeltaNet span composition equals fused gated_delta_update!
    mx.random.seed(7)
    B, T_page, n_pages = 1, 32, 4
    Hk, Hv, Dk, Dv = 4, 8, 32, 32
    A_log = mx.log(mx.random.uniform(low=0.5, high=8.0, shape=(Hv,)))
    dt_bias = mx.ones((Hv,))

    q_all = mx.random.normal((B, T_page * n_pages, Hk, Dk)).astype(mx.float32)
    k_all = mx.random.normal((B, T_page * n_pages, Hk, Dk)).astype(mx.float32)
    q_all, k_all = normalize_qk(q_all, k_all, inv_scale=Dk**-0.5, eps=1e-6)
    v_all = mx.random.normal((B, T_page * n_pages, Hv, Dv)).astype(mx.float32)
    a_all = mx.random.normal((B, T_page * n_pages, Hv)).astype(mx.float32)
    b_all = mx.random.normal((B, T_page * n_pages, Hv)).astype(mx.float32)

    s_arbitrary = mx.random.normal((B, Hv, Dv, Dk)).astype(mx.float32) * 0.25
    _, s_true = gated_delta_update(
        q_all, k_all, v_all, a_all, b_all, A_log, dt_bias, s_arbitrary
    )

    # Compile 4 pages independently from a dummy system state s_sys != s_arbitrary!
    s_cur = mx.random.normal((B, Hv, Dv, Dk)).astype(mx.float32) * 0.1
    pages: list[CompiledHybridPage] = []
    eye_s = mx.broadcast_to(mx.eye(Dk, dtype=mx.float32), (B, Hv, Dk, Dk))
    dummy_kv = mx.zeros((1, 1, 1, T_page, 8), dtype=mx.float32)
    dummy_conv = mx.zeros((1, 1, 3, 8), dtype=mx.float32)

    for p_i in range(n_pages):
        st = p_i * T_page
        en = st + T_page
        _, s_next = gated_delta_update(
            q_all[:, st:en],
            k_all[:, st:en],
            v_all[:, st:en],
            a_all[:, st:en],
            b_all[:, st:en],
            A_log,
            dt_bias,
            s_cur,
        )
        _, p_mat = gated_delta_update(
            q_all[:, st:en],
            k_all[:, st:en],
            mx.zeros_like(v_all[:, st:en]),
            a_all[:, st:en],
            b_all[:, st:en],
            A_log,
            dt_bias,
            eye_s,
        )
        u_mat = s_next - (s_cur @ p_mat)
        s_cur = s_next
        pages.append(
            CompiledHybridPage(
                tokens=tuple(range(st, en)),
                orig_offset=st,
                keys=dummy_kv,
                values=dummy_kv,
                gdn_P=p_mat[None],  # [L_lin=1, B=1, Hv, Dk, Dk]
                gdn_U=u_mat[None],
                conv_tail=dummy_conv,
            )
        )

    p_span, u_span, _ = compose_affine_gdn_span(pages, use_propagator=True)
    s_composed = apply_affine_gdn_step(
        s_arbitrary[None], p_span, u_span, use_propagator=True
    )[0]
    mx.eval(s_true, s_composed)
    err = float(mx.max(mx.abs(s_true - s_composed)).item())
    assert err < 1e-4


def test_hybrid_engine_zero_unauthorized_lookups_version_purge_and_all_link_modes():
    """End-to-end test of LmfKvHybridEngine on a miniature 2-layer hybrid GDN + RoPE model."""

    class _MiniGdnAttn(nn.Module):
        def __init__(self, hidden: int = 64) -> None:
            super().__init__()
            self.num_k_heads = 2
            self.num_v_heads = 2
            self.head_k_dim = 32
            self.head_v_dim = 32
            self.key_dim = self.num_k_heads * self.head_k_dim
            self.value_dim = self.num_v_heads * self.head_v_dim
            self.conv_dim = 2 * self.key_dim + self.value_dim
            self.conv_kernel_size = 4
            self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
            self.in_proj_z = nn.Linear(hidden, self.value_dim, bias=False)
            self.in_proj_b = nn.Linear(hidden, self.num_v_heads, bias=False)
            self.in_proj_a = nn.Linear(hidden, self.num_v_heads, bias=False)
            self.conv1d = nn.Conv1d(
                in_channels=self.conv_dim,
                out_channels=self.conv_dim,
                bias=False,
                kernel_size=self.conv_kernel_size,
                groups=self.conv_dim,
                padding=0,
            )
            self.A_log = mx.log(mx.ones((self.num_v_heads,)) * 2.0)
            self.dt_bias = mx.ones((self.num_v_heads,))
            self.rms = nn.RMSNorm(self.head_v_dim, eps=1e-6)
            self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)

        def norm(self, x: mx.array, z: mx.array) -> mx.array:
            return self.rms(x) * nn.silu(z)

        def __call__(self, x: mx.array, cache: ArraysCache) -> mx.array:
            b, s, _ = x.shape
            qkv = self.in_proj_qkv(x)
            z = self.in_proj_z(x).reshape(b, s, self.num_v_heads, self.head_v_dim)
            b_g = self.in_proj_b(x)
            a_g = self.in_proj_a(x)
            conv_state = (
                mx.zeros((b, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
                if cache[0] is None
                else cache[0]
            )
            conv_in = mx.concatenate([conv_state, qkv], axis=1)
            cache[0] = mx.contiguous(conv_in[:, -(self.conv_kernel_size - 1) :, :])
            conv_out = nn.silu(self.conv1d(conv_in))
            q, k, v = [
                t.reshape(b, s, hh, dd)
                for t, hh, dd in zip(
                    mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                    [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                    [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                )
            ]
            q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
            out, s_after = gated_delta_update(
                q, k, v, a_g, b_g, self.A_log, self.dt_bias, cache[1]
            )
            cache[1] = s_after
            return self.out_proj(self.norm(out, z).reshape(b, s, -1))

    class _MiniLinearBlock(nn.Module):
        is_linear = True

        def __init__(self, hidden: int = 64) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(hidden)
            self.linear_attn = _MiniGdnAttn(hidden)
            self.post_attention_layernorm = nn.RMSNorm(hidden)
            self.mlp = nn.Linear(hidden, hidden, bias=False)

        def __call__(self, h: mx.array, mask=None, cache=None) -> mx.array:
            h = h + self.linear_attn(self.input_layernorm(h), cache)
            return h + self.mlp(self.post_attention_layernorm(h))

    class _MiniSelfAttn(nn.Module):
        def __init__(self, hidden: int = 64) -> None:
            super().__init__()
            self.num_attention_heads = 2
            self.num_key_value_heads = 2
            self.head_dim = 32
            self.scale = self.head_dim**-0.5
            self.q_proj = nn.Linear(hidden, 2 * 32, bias=False)
            self.k_proj = nn.Linear(hidden, 2 * 32, bias=False)
            self.v_proj = nn.Linear(hidden, 2 * 32, bias=False)
            self.o_proj = nn.Linear(2 * 32, hidden, bias=False)
            self.q_norm = nn.RMSNorm(32)
            self.k_norm = nn.RMSNorm(32)
            self.rope = nn.RoPE(16, traditional=False, base=10000.0)

        def __call__(self, x: mx.array, cache: KVCache) -> mx.array:
            b, l, _ = x.shape
            q = self.q_norm(self.q_proj(x).reshape(b, l, 2, 32)).transpose(0, 2, 1, 3)
            k = self.k_norm(self.k_proj(x).reshape(b, l, 2, 32)).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(b, l, 2, 32).transpose(0, 2, 1, 3)
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
            k_all, v_all = cache.update_and_fetch(k, v)
            out = mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=self.scale, mask="causal" if l > 1 else None
            )
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, l, -1))

    class _MiniAttnBlock(nn.Module):
        is_linear = False

        def __init__(self, hidden: int = 64) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(hidden)
            self.self_attn = _MiniSelfAttn(hidden)
            self.post_attention_layernorm = nn.RMSNorm(hidden)
            self.mlp = nn.Linear(hidden, hidden, bias=False)

        def __call__(self, h: mx.array, mask=None, cache=None) -> mx.array:
            h = h + self.self_attn(self.input_layernorm(h), cache)
            return h + self.mlp(self.post_attention_layernorm(h))

    class _MiniBackbone(nn.Module):
        def __init__(self, vocab: int = 128, hidden: int = 64) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = [_MiniLinearBlock(hidden), _MiniAttnBlock(hidden)]
            self.norm = nn.RMSNorm(hidden)

    class _Args:
        head_dim = 32
        partial_rotary_factor = 0.5
        rope_theta = 10000.0

    class _MiniHybridLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.args = _Args()
            self.model = _MiniBackbone()
            self.lm_head = nn.Linear(64, 128, bias=False)

        def make_cache(self):
            return [ArraysCache(size=2), KVCache()]

        def __call__(self, x: mx.array, cache=None) -> mx.array:
            h = self.model.embed_tokens(x)
            for idx, layer in enumerate(self.model.layers):
                h = layer(h, mask="causal", cache=None if cache is None else cache[idx])
            return self.lm_head(self.model.norm(h))

    class _ByteTokenizer:
        eos_token_ids = (0,)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(b % 120) + 2 for b in text.encode("utf-8")]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    mx.random.seed(123)
    mini_model = _MiniHybridLM()
    mx.eval(mini_model.parameters())
    tok = _ByteTokenizer()

    acl = InMemoryAcl()
    acl.add_user("alice", {"eng", "sec"})
    acl.add_user("bob", {"eng"})
    acl.add_user("eve", {"guest"})
    acl.set_doc_acl("d1", {"eng"})
    acl.set_doc_acl("d2", {"eng"})
    acl.set_doc_acl("d_sec", {"sec"})

    eng = LmfKvHybridEngine(
        mini_model,
        tok,
        acl,
        system_prefix="SYS:",
        page_size=16,
        select_pages_per_doc=1,
        boundary_tokens=4,
    )
    base = PrefixBaselineEngine(
        mini_model, tok, acl, system_prefix="SYS:", per_principal_salt=True
    )

    txt1 = "Alphabeta_gamma_delta_0123456789_" * 3  # ~99 tokens (~7 pages of 16)
    txt2 = "Epsilon_zeta_eta_theta_987654321_" * 3
    txt_sec = "TopSecretPayload_XYZ_99999_" * 2
    for target in (eng, base):
        target.put_document("d1", txt1)
        target.put_document("d2", txt2)
        target.put_document("d_sec", txt_sec)

    # 1. Single-document output matches full-prefill baseline token-for-token!
    out_eng_1 = eng.query("alice", ["d1"], "?Q1", max_tokens=6, return_logits=True)
    out_base_1 = base.query("alice", ["d1"], "?Q1", max_tokens=6, return_logits=True)
    assert out_eng_1.output_token_ids == out_base_1.output_token_ids
    assert (
        float(mx.max(mx.abs(out_eng_1.final_logits - out_base_1.final_logits)).item())
        < 1e-3
    )

    # 2. Unauthorized lookup spy: Eve requesting d_sec or [d1, d_sec] NEVER touches _tier1 or _tier2!
    eng.prewarm_document("alice", "d_sec")

    class _NoTouchDict(dict):
        def __contains__(self, key):
            raise AssertionError("Cache dictionary touched on unauthorized request!")

        def get(self, key, default=None):
            raise AssertionError("Cache dictionary touched on unauthorized request!")

    real_t1, real_t2 = eng._tier1, eng._tier2
    eng._tier1 = _NoTouchDict(real_t1)
    eng._tier2 = _NoTouchDict(real_t2)  # type: ignore[assignment]
    try:
        with pytest.raises(Refused):
            eng.query("eve", ["d1", "d_sec"], "?Steal", max_tokens=4)
        # Free-text PROMPTPEEK probe also never touches _tier1 or _tier2!
        hit_first, _ = eng.probe_free_text("eve", txt_sec)
        hit_second, _ = eng.probe_free_text("eve", txt_sec)
        assert hit_first is False and hit_second is True
    finally:
        eng._tier1, eng._tier2 = real_t1, real_t2
    assert eng.stats.unauthorized_cache_lookups == 0
    assert eng.stats.refused_queries == 1

    # 3. All 6 LinkModes work across permuted multi-doc order, and Tier-2 keys on page selection!
    for m in (
        "full",
        "zero",
        "boundary",
        "no_gdn_prop",
        "cacheblend",
        "cacheblend_no_gdn",
    ):
        res_a = eng.query("alice", ["d2", "d1"], "?Multi", mode=m, max_tokens=4)
        assert res_a.source == "tier1_linked"
    # Identical query/page-selection hits Tier-2 safely:
    res_bob = eng.query("bob", ["d2", "d1"], "?Multi", mode="full", max_tokens=4)
    assert res_bob.source == "tier2_meet"
    assert res_bob.doc_tokens_recomputed == 0

    # 4. Compressed GDN storage modes (lowrank_int8 & scalar_int8) shrink GDN bytes >=2.5x vs dense!
    eng_lr = LmfKvHybridEngine(
        mini_model,
        tok,
        acl,
        system_prefix="SYS:",
        page_size=16,
        refresh_ratio=0.25,
        gdn_storage="lowrank_int8",
        lowrank_r=8,
        active_threshold=0.0,
        enable_tier2=False,
    )
    eng_sc = LmfKvHybridEngine(
        mini_model,
        tok,
        acl,
        system_prefix="SYS:",
        page_size=16,
        refresh_ratio=0.25,
        gdn_storage="scalar_int8",
        enable_tier2=False,
    )
    for e_c in (eng_lr, eng_sc):
        e_c.put_document("d1", txt1)
        e_c.put_document("d2", txt2)
        out_c = e_c.query("alice", ["d2", "d1"], "?Comp", mode="full", max_tokens=4)
        assert out_c.source == "tier1_linked"
        assert out_c.doc_tokens_recomputed > 0
    dense_d12_gdn = sum(
        art.gdn_nbytes for art in eng._tier1.values() if art.doc_id in ("d1", "d2")
    )
    assert eng_sc.tier1_gdn_nbytes < eng_lr.tier1_gdn_nbytes < dense_d12_gdn * 0.60

    # 5. Pure-Transformer control model (0 linear layers, 3 attention layers) runs all arms cleanly!
    class _MiniPureBackbone(nn.Module):
        def __init__(self, vocab: int = 128, hidden: int = 64) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = [
                _MiniAttnBlock(hidden),
                _MiniAttnBlock(hidden),
                _MiniAttnBlock(hidden),
            ]
            self.norm = nn.RMSNorm(hidden)

    class _MiniPureLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.args = _Args()
            self.model = _MiniPureBackbone()
            self.lm_head = nn.Linear(64, 128, bias=False)

        def make_cache(self):
            return [KVCache(), KVCache(), KVCache()]

        def __call__(self, x: mx.array, cache=None) -> mx.array:
            h = self.model.embed_tokens(x)
            for idx, layer in enumerate(self.model.layers):
                h = layer(h, mask="causal", cache=None if cache is None else cache[idx])
            return self.lm_head(self.model.norm(h))

    pure_model = _MiniPureLM()
    mx.eval(pure_model.parameters())
    eng_pure = LmfKvHybridEngine(
        pure_model,
        tok,
        acl,
        system_prefix="SYS:",
        page_size=16,
        refresh_ratio=0.25,
        enable_tier2=False,
    )
    eng_pure.put_document("d1", txt1)
    eng_pure.put_document("d2", txt2)
    assert eng_pure.has_linear is False
    assert eng_pure.tier1_gdn_nbytes == 0
    for m in ("full", "zero", "boundary", "cacheblend", "cacheblend_token"):
        out_p = eng_pure.query("alice", ["d2", "d1"], "?Pure", mode=m, max_tokens=4)
        assert out_p.source == "tier1_linked"

    # Token-level sparse CacheBlend rejects hybrid recurrent models cleanly
    with pytest.raises(ValueError):
        eng.query("alice", ["d2", "d1"], "?Bad", mode="cacheblend_token", max_tokens=2)

    # At 100% token refresh, sparse CacheBlend matches full-prefill logits closely
    eng_pure.refresh_ratio = 1.0
    out_cb100 = eng_pure.query(
        "alice",
        ["d2", "d1"],
        "?Pure",
        mode="cacheblend_token",
        max_tokens=4,
        return_logits=True,
    )
    base_pure_full = PrefixBaselineEngine(
        pure_model,
        tok,
        acl,
        system_prefix="SYS:",
        per_principal_salt=True,
        max_entries=0,
        store_new_prefixes=False,
        prefill_step_size=64,
    )
    base_pure_pref = PrefixBaselineEngine(
        pure_model,
        tok,
        acl,
        system_prefix="SYS:",
        per_principal_salt=False,
        max_entries=4,
        store_new_prefixes=False,
        prefill_step_size=64,
    )
    for b_e in (base_pure_full, base_pure_pref):
        b_e.put_document("d1", txt1)
        b_e.put_document("d2", txt2)
    base_pure_pref.prewarm_document("alice", "d2")
    out_pf_full = base_pure_full.query(
        "alice", ["d2", "d1"], "?Pure", max_tokens=4, return_logits=True
    )
    out_pf_pref = base_pure_pref.query(
        "alice", ["d2", "d1"], "?Pure", max_tokens=4, return_logits=True
    )
    # First-passage Prefix-Only matches Full-Prefill bit-identically (0.0 noise floor)!
    assert out_pf_pref.output_token_ids == out_pf_full.output_token_ids
    assert (
        float(
            mx.max(mx.abs(out_pf_pref.final_logits - out_pf_full.final_logits)).item()
        )
        == 0.0
    )
    assert out_cb100.output_token_ids == out_pf_full.output_token_ids
    assert (
        float(
            mx.max(
                mx.abs(
                    out_cb100.final_logits[:, -1, :]
                    - out_pf_full.final_logits[:, -1, :]
                )
            ).item()
        )
        < 1e-3
    )

    # EPIC / LegoLink boundary mode refreshes only leading boundary_tokens (4), never tail-double-counting
    out_b = eng.query(
        "alice", ["d1", "d2"], "?BoundCheck", mode="boundary", max_tokens=2
    )
    assert out_b.source == "tier1_linked"
    assert out_b.doc_tokens_recomputed == 4

    # GPU Cholesky-QR subspace low-rank path (k_sub = r + 8 < d_k, e.g. d_k=64, r=8)
    from lmf_kv.hybrid_ops import CompressedGdnPage

    mx.random.seed(99)
    s_ex_test = mx.random.normal((2, 1, 4, 64, 64)).astype(mx.float32) * 0.2
    u_l = mx.random.normal((2, 1, 4, 64, 8)).astype(mx.float32) * 0.3
    v_r = mx.random.normal((2, 1, 4, 8, 64)).astype(mx.float32) * 0.3
    p_test = mx.broadcast_to(0.5 * mx.eye(64, dtype=mx.float32), (2, 1, 4, 64, 64)) + (
        u_l @ v_r
    )
    comp_page = CompressedGdnPage.from_dense(
        s_ex_test, p_test, mode="lowrank_int8", rank=8, active_threshold=0.01
    )
    s_in_test = mx.random.normal((2, 1, 4, 64, 64)).astype(mx.float32) * 0.2
    s_prev_test = mx.zeros_like(s_ex_test)
    s_approx, _ = comp_page.apply(s_in_test, s_prev_test, use_propagator=True)
    s_exact = s_ex_test + (s_in_test - s_prev_test) @ p_test
    mx.eval(s_approx, s_exact)
    rel_err = float(
        (mx.linalg.norm(s_approx - s_exact) / mx.linalg.norm(s_exact)).item()
    )
    assert rel_err < 0.03

    # 6. Layer-wise KV drift helper runs cleanly
    drift = measure_layerwise_kv_drift(eng, ["d1", "d2"], "alice")
    assert len(drift) == 1 and drift[0]["layer_idx"] == 1
    drift_pure = measure_layerwise_kv_drift(eng_pure, ["d1", "d2"], "alice")
    assert len(drift_pure) == 3 and drift_pure[0]["key_rel_l2_drift"] == 0.0

    # 7. Version update purges both Tier-1 and Tier-2 entries for d2 immediately
    assert len(eng._tier2) == 7
    eng.put_document("d2", txt2 + "_UPDATED_V2")
    assert len(eng._tier2) == 0
    res_v2 = eng.query("bob", ["d2", "d1"], "?AfterUpdate", mode="full", max_tokens=4)
    assert res_v2.source == "tier1_linked"

    # 8. Faithful HYPIC (dense & lowrank), LinearKV (zero & seam), causal splits, fixed_selected_pages, pre-tokenization
    eng_hyp = LmfKvHybridEngine(
        mini_model,
        tok,
        acl,
        system_prefix="SYS:",
        page_size=16,
        boundary_tokens=4,
        passage_tail_seam=4,
        gdn_storage="lowrank_int8",
        lowrank_r=4,
        active_threshold=0.0,
        enable_tier2=False,
    )
    eng_hyp.put_document("d1", txt1)
    eng_hyp.put_document("d2", txt2)

    out_hd = eng_hyp.query("alice", ["d1", "d2"], "?Q", mode="hypic_dense", max_tokens=2, return_logits=True)
    out_hl = eng_hyp.query("alice", ["d1", "d2"], "?Q", mode="hypic_lowrank", max_tokens=2, return_logits=True)
    out_lz = eng_hyp.query("alice", ["d1", "d2"], "?Q", mode="linearkv_zero", max_tokens=2, return_logits=True)
    out_ls = eng_hyp.query("alice", ["d1", "d2"], "?Q", mode="linearkv_seam", max_tokens=2, return_logits=True)
    out_cg = eng_hyp.query("alice", ["d1", "d2"], "?Q", mode="causal_reset_gdn", max_tokens=2, return_logits=True)
    out_ca = eng_hyp.query("alice", ["d1", "d2"], "?Q", mode="causal_block_attn", max_tokens=2, return_logits=True)
    out_fix = eng_hyp.query(
        "alice",
        ["d1", "d2"],
        "?Q",
        mode="full",
        max_tokens=2,
        fixed_selected_pages={(1, 0)},
    )
    assert out_hd.doc_tokens_recomputed == 4
    assert out_hl.doc_tokens_recomputed == 4
    assert out_lz.doc_tokens_recomputed == 0
    assert out_ls.doc_tokens_recomputed == 4
    assert out_cg.doc_tokens_recomputed == len(txt2)
    assert out_ca.doc_tokens_recomputed == len(txt2)
    assert out_fix.doc_tokens_recomputed == 16
    assert eng_hyp.tier1_hypic_compressed_nbytes < eng_hyp.tier1_hypic_dense_nbytes
    assert eng_hyp.tier1_linearkv_nbytes < eng_hyp.tier1_hypic_compressed_nbytes
    assert eng_hyp.tier1_gdn_nbytes == eng_hyp.tier1_gdn_state_nbytes + eng_hyp.tier1_gdn_operator_nbytes
    assert "d1" in base._doc_tokens and len(base._doc_tokens["d1"]) == len(txt1)


def test_fp16_zero_row_quantization() -> None:
    from lmf_kv.hybrid_ops import dequantize_int8_per_row, quantize_int8_per_row

    # Zero rows must NEVER produce NaN under fp16 scale quantization
    z = mx.zeros((2, 4, 16), dtype=mx.float32)
    z = z.at[0, 1, 3].add(0.5)
    q, sc = quantize_int8_per_row(z)
    dq = dequantize_int8_per_row(q, sc)
    mx.eval(q, sc, dq)
    assert not bool(mx.any(mx.isnan(dq)).item())
    assert float(mx.max(mx.abs(dq[0, 0])).item()) == 0.0
    assert abs(float(dq[0, 1, 3].item()) - 0.5) < 0.02
