"""Capability-gated access control, monotonic clocks, and epoch-leased authorization."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass


class Refused(PermissionError):
    """Uniform authorization failure raised prior to any shared cache lookup."""


class Clock(ABC):
    @abstractmethod
    def now(self) -> float:
        """Current monotonic timestamp in seconds."""


class MonotonicClock(Clock):
    def now(self) -> float:
        return time.monotonic()


class ManualClock(Clock):
    """Deterministic controllable clock for lease and revocation tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("Cannot advance ManualClock backwards.")
        self._t += float(seconds)
        return self._t


@dataclass(frozen=True)
class AclChange:
    """Notification emitted after an ACL mutation."""

    docs: frozenset[str] | None
    principals: frozenset[str] | None
    epoch: int


ChangeCallback = Callable[[AclChange], None]


class AclProvider(ABC):
    @abstractmethod
    def can_read(self, principal: str, doc_id: str) -> bool:
        """Return True iff principal is currently authorized to read doc_id."""

    @abstractmethod
    def doc_label_signature(self, doc_id: str) -> tuple[str, ...]:
        """Canonical sorted group/label tuple currently governing doc_id."""

    @abstractmethod
    def doc_epoch(self, doc_id: str) -> int:
        """Monotonic epoch counter bumped whenever doc_id's ACL changes."""

    @abstractmethod
    def epoch(self) -> int:
        """Global monotonic ACL epoch counter."""

    def subscribe(self, callback: ChangeCallback) -> Callable[[], None]:
        return lambda: None


class InMemoryAcl(AclProvider):
    """Thread-safe group-lattice ACL provider with push callbacks and simulated push drops."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._members: dict[str, set[str]] = {}
        self._doc_acl: dict[str, set[str]] = {}
        self._doc_epochs: dict[str, int] = {}
        self._epoch = 0
        self._listeners: list[ChangeCallback] = []
        self._drop_notifications = False

    def set_drop_notifications(self, drop: bool) -> None:
        """Simulate lost push revocation notifications to test lease expiry bounds."""
        with self._lock:
            self._drop_notifications = bool(drop)

    def add_user(self, principal: str, groups: Iterable[str]) -> None:
        with self._lock:
            self._members.setdefault(principal, set()).update(groups)
            self._epoch += 1
            ev = AclChange(
                docs=None, principals=frozenset({principal}), epoch=self._epoch
            )
            listeners = [] if self._drop_notifications else list(self._listeners)
        for cb in listeners:
            cb(ev)

    def revoke_membership(self, principal: str, group: str) -> None:
        with self._lock:
            if principal in self._members:
                self._members[principal].discard(group)
            self._epoch += 1
            affected_docs = frozenset(
                d for d, gs in self._doc_acl.items() if group in gs
            )
            ev = AclChange(
                docs=affected_docs or None,
                principals=frozenset({principal}),
                epoch=self._epoch,
            )
            listeners = [] if self._drop_notifications else list(self._listeners)
        for cb in listeners:
            cb(ev)

    def set_doc_acl(self, doc_id: str, groups: Iterable[str]) -> None:
        with self._lock:
            self._doc_acl[doc_id] = set(groups)
            self._epoch += 1
            self._doc_epochs[doc_id] = self._epoch
            ev = AclChange(docs=frozenset({doc_id}), principals=None, epoch=self._epoch)
            listeners = [] if self._drop_notifications else list(self._listeners)
        for cb in listeners:
            cb(ev)

    def delete_doc_acl(self, doc_id: str) -> None:
        with self._lock:
            self._doc_acl.pop(doc_id, None)
            self._epoch += 1
            self._doc_epochs[doc_id] = self._epoch
            ev = AclChange(docs=frozenset({doc_id}), principals=None, epoch=self._epoch)
            listeners = [] if self._drop_notifications else list(self._listeners)
        for cb in listeners:
            cb(ev)

    def can_read(self, principal: str, doc_id: str) -> bool:
        with self._lock:
            u_groups = self._members.get(principal)
            d_groups = self._doc_acl.get(doc_id)
            if not u_groups or not d_groups:
                return False
            return bool(u_groups & d_groups)

    def doc_label_signature(self, doc_id: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._doc_acl.get(doc_id, ())))

    def doc_epoch(self, doc_id: str) -> int:
        with self._lock:
            return self._doc_epochs.get(doc_id, 0)

    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def users(self) -> list[str]:
        with self._lock:
            return sorted(self._members)

    def audience(self, doc_id: str) -> frozenset[str]:
        with self._lock:
            return frozenset(u for u in self._members if self.can_read(u, doc_id))

    def intersection_audience(self, doc_ids: Sequence[str]) -> frozenset[str]:
        with self._lock:
            if not doc_ids:
                return frozenset(self._members)
            aud = set(self._members)
            for d in doc_ids:
                aud &= {u for u in aud if self.can_read(u, d)}
            return frozenset(aud)

    def subscribe(self, callback: ChangeCallback) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(callback)

        def _unsub() -> None:
            with self._lock:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return _unsub


@dataclass
class _LeaseEntry:
    expires_at: float
    doc_epoch: int


class LeaseAuthorizer:
    """Constant-shape pre-cache entitlement check with push + bounded-lease revocation."""

    def __init__(
        self,
        acl: AclProvider,
        *,
        lease_s: float = 30.0,
        clock: Clock | None = None,
        secret_key: bytes | None = None,
    ) -> None:
        if lease_s < 0:
            raise ValueError("lease_s must be non-negative.")
        self._acl = acl
        self._lease_s = float(lease_s)
        self._clock = clock or MonotonicClock()
        self._secret = secret_key or secrets.token_bytes(32)
        self._lock = threading.RLock()
        self._leases: dict[tuple[str, str], _LeaseEntry] = {}
        self._principal_epochs: dict[str, int] = {}
        self._unsub = self._acl.subscribe(self._on_acl_change)

    def _on_acl_change(self, change: AclChange) -> None:
        with self._lock:
            if change.principals is not None:
                for p in change.principals:
                    self._principal_epochs[p] = change.epoch
            to_drop = [
                (p, d)
                for (p, d) in self._leases
                if (change.principals is None or p in change.principals)
                and (change.docs is None or d in change.docs)
            ]
            for key in to_drop:
                del self._leases[key]

    def close(self) -> None:
        self._unsub()

    def authorize_and_mint(
        self,
        principal: str,
        docs: Sequence[tuple[str, int, str] | None],
        requested_ids: Sequence[str],
    ) -> tuple[str, ...]:
        """Constant-shape entitlement check over all requested_ids (no early exit).

        ``docs[i]`` is ``(doc_id, version, sha256_hex)`` if the document exists in
        storage, or ``None`` if missing/deleted. Raises uniform ``Refused("refused")``
        if any document is missing or unauthorized, before touching any shared cache.
        Returns one HMAC capability key per document in ``requested_ids``.
        """
        if len(docs) != len(requested_ids):
            raise ValueError("docs and requested_ids length mismatch.")

        now = self._clock.now()
        all_ok = len(requested_ids) > 0
        minted_inputs: list[tuple[str, int, str, tuple[str, ...], int]] = []

        with self._lock:
            for meta, req_id in zip(docs, requested_ids):
                # Evaluate ACL check even when meta is None so control-flow shape stays uniform.
                lease_key = (principal, req_id)
                lease = self._leases.get(lease_key)
                if lease is not None and now < lease.expires_at and self._lease_s > 0:
                    allowed = True
                    d_epoch = lease.doc_epoch
                else:
                    if lease is not None:
                        del self._leases[lease_key]
                    allowed = self._acl.can_read(principal, req_id)
                    d_epoch = self._acl.doc_epoch(req_id)
                    if allowed and meta is not None and self._lease_s > 0:
                        self._leases[lease_key] = _LeaseEntry(
                            expires_at=now + self._lease_s,
                            doc_epoch=d_epoch,
                        )

                label_sig = self._acl.doc_label_signature(req_id)
                if meta is None or not allowed or not label_sig:
                    all_ok = False
                    minted_inputs.append((req_id, 0, "", (), 0))
                else:
                    doc_id, version, sha_hex = meta
                    minted_inputs.append((doc_id, version, sha_hex, label_sig, d_epoch))

        if not all_ok:
            raise Refused("refused")

        return tuple(
            self._hmac_doc_capability(doc_id, version, sha_hex, label_sig, d_epoch)
            for doc_id, version, sha_hex, label_sig, d_epoch in minted_inputs
        )

    def _hmac_doc_capability(
        self,
        doc_id: str,
        version: int,
        sha_hex: str,
        label_sig: tuple[str, ...],
        doc_epoch: int,
    ) -> str:
        msg = (
            f"DOC|{doc_id}|v={version}|sha={sha_hex}|"
            f"acl={','.join(label_sig)}|ep={doc_epoch}"
        ).encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def meet_capability(self, ordered_doc_capabilities: Sequence[str]) -> str:
        """Tier-2 composite capability over an ordered sequence of Tier-1 capabilities."""
        msg = ("MEET|" + "|".join(ordered_doc_capabilities)).encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def principal_text_capability(
        self, principal: str, raw_tokens: Sequence[int]
    ) -> str:
        """Principal-private capability for free-text prompts (defeats PROMPTPEEK)."""
        with self._lock:
            p_ep = self._principal_epochs.get(principal, 0)
        tok_digest = hashlib.sha256(
            ",".join(str(t) for t in raw_tokens).encode("utf-8")
        ).hexdigest()
        msg = f"USER|{principal}|ep={p_ep}|tok={tok_digest}".encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()
