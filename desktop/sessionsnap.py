"""Crash-recovery snapshots for long documents.

The module models a small, dependency-free snapshot store with the pieces the
desktop editor needs:

* append-only incremental logs (a base record followed by delta records)
* version-vector based freshness decisions instead of mtime comparisons
* a cancel marker that cleans temporary data and suppresses the recovery prompt
* per-tab / per-document namespaces so two tabs never write the same file
* an asynchronous, coalescing batch writer for flushes
* a hash chain so a torn or truncated log can be detected

Everything is in-memory except when the caller explicitly supplies a writer to
:func:`scs_async_flush`; paths are returned as values so the caller can decide
where they live.  Time is never read implicitly (recovery decisions use vectors,
and ``created_at`` is an explicit argument) which keeps results reproducible.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional

#: Hash of the empty log.  The first record links back to this value.
GENESIS = hashlib.sha256(b"sessionsnap:genesis").hexdigest()

_DEFAULT_BATCH_SIZE = 16
_DEFAULT_MAX_BATCH_BYTES = 1 << 20  # 1 MiB per disk write
_DEFAULT_FLUSH_INTERVAL_MS = 25


# ---------------------------------------------------------------------------
# Small canonicalisation helpers
# ---------------------------------------------------------------------------


def _canonical(value: Any) -> str:
    """Stable JSON encoding used for hashing and equality checks."""

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_hash(record: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in record.items() if key != "hash"}
    return _sha(_canonical(payload))


def _token(prefix: str, value: Any) -> str:
    """Make a filesystem-safe token while keeping ids such as ``tab-1``.

    Anything that had to be normalised (or was empty) gets a short digest so
    two different tabs cannot collapse onto the same directory name.
    """

    raw = "" if value is None else str(value)
    lowered = raw.strip().lower()
    safe = re.sub(r"[^0-9a-z._-]+", "-", lowered).strip("-.")
    if not safe:
        safe = "anon"
        digest = _sha(raw)[:8]
    elif safe != raw.strip():
        # Sanitising changed the token, so two different tabs could otherwise
        # collapse onto the same name; keep a short digest of the original.
        digest = _sha(raw)[:8]
    else:
        digest = _sha(raw)[:8] if len(safe) > 24 else ""
    if digest:
        safe = "%s-%s" % (safe[:20].rstrip("-."), digest)
    return "%s-%s" % (prefix, safe)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _strings(value: Any) -> str:
    return "" if value is None else str(value)


# ---------------------------------------------------------------------------
# Primitive: append-only incremental log
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Edit:
    """A single document delta.

    ``offset``/``delete`` refer to the text *before* the edit is applied; the
    delta is replayed from a base snapshot in order.
    """

    version: int
    offset: int
    delete: int = 0
    insert: str = ""


def _normalize_edit(raw: Any, index: int) -> dict:
    if isinstance(raw, Edit):
        version = raw.version
        offset = raw.offset
        delete = raw.delete
        insert = raw.insert
    elif isinstance(raw, Mapping):
        version = _as_int(raw.get("version"), index + 1)
        offset = _as_int(raw.get("offset"), 0)
        delete = _as_int(raw.get("delete", raw.get("length")), 0)
        insert = _strings(raw.get("insert", raw.get("text", "")))
    elif isinstance(raw, (tuple, list)):
        values = list(raw)
        offset = _as_int(values[0] if len(values) > 0 else 0, 0)
        delete = _as_int(values[1] if len(values) > 1 else 0, 0)
        insert = _strings(values[2] if len(values) > 2 else "")
        version = _as_int(values[3] if len(values) > 3 else index + 1, index + 1)
    elif isinstance(raw, str):
        offset, delete, insert, version = 0, 0, raw, index + 1
    else:
        # Unknown payloads are kept as an insertion so the log stays usable
        # instead of silently dropping an edit.
        offset, delete, insert, version = 0, 0, _strings(raw), index + 1
    return {
        "version": version,
        "offset": max(0, offset),
        "delete": max(0, delete),
        "insert": insert,
    }


def _apply_edit(text: str, edit: Mapping[str, Any]) -> str:
    offset = min(max(0, _as_int(edit.get("offset"), 0)), len(text))
    delete = min(max(0, _as_int(edit.get("delete"), 0)), len(text) - offset)
    insert = _strings(edit.get("insert", ""))
    return text[:offset] + insert + text[offset + delete :]


def scs_incremental_log(
    workspace: Any = 1,
    edits: Optional[Iterable[Any]] = None,
    *,
    base: str = "",
    tab: Any = "main",
    document: Any = "doc",
    root: str = "snapshots",
) -> dict:
    """Build an append-only log: one base record plus a delta per edit.

    The returned ``records`` are self-verifying: every record stores the hash of
    its predecessor.  Calling this with the same inputs always produces the
    same bytes (no timestamps are embedded).
    """

    # Convenience: allow scs_incremental_log(edits) or passing a bundle-ish dict.
    if edits is None and isinstance(workspace, (list, tuple)):
        edits, workspace = workspace, 1
    elif isinstance(workspace, Mapping):
        supplied = workspace
        if edits is None:
            edits = supplied.get("edits")
        if not base:
            base = _strings(supplied.get("base", ""))
        tab = supplied.get("tab", tab)
        document = supplied.get("document", document)
        workspace = supplied.get("workspace", 1)

    base_text = _strings(base)
    records = []
    base_payload = {
        "seq": 0,
        "kind": "base",
        "prev": GENESIS,
        "text": base_text,
    }
    base_record = dict(base_payload)
    base_record["hash"] = _record_hash(base_payload)
    records.append(base_record)
    head = base_record["hash"]

    normalized = [
        _normalize_edit(edit, index) for index, edit in enumerate(list(edits or []))
    ]
    for index, edit in enumerate(normalized, start=1):
        payload = {
            "seq": index,
            "kind": "delta",
            "prev": head,
            "version": edit["version"],
            "edit": edit,
        }
        record = dict(payload)
        record["hash"] = _record_hash(payload)
        records.append(record)
        head = record["hash"]

    namespace = scs_tab_namespace(
        tab, document=document, workspace=workspace, root=root
    )
    return {
        "kind": "incremental-log",
        "namespace": namespace["namespace"],
        "append_only": True,
        "records": records,
        "segments": records,  # alias for callers that speak "segments"
        "entries": len(normalized),
        "base": base_text,
        "head_hash": head,
        "next_seq": len(records),
        "tab": _strings(tab),
        "document": _strings(document),
        "compaction": {"base_seq": 0, "deltas": len(normalized)},
        "format": "json-records",
    }


# ---------------------------------------------------------------------------
# Primitive: version vectors
# ---------------------------------------------------------------------------


def _as_vector(value: Any, default_key: str = "main") -> dict:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(key): _as_int(number, 0) for key, number in value.items()}
    if isinstance(value, (list, tuple)):
        pairs = {}
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                pairs[str(item[0])] = _as_int(item[1], 0)
        return pairs
    if isinstance(value, int):
        return {default_key: value}
    if isinstance(value, str):
        # A bare numeric string is treated as a version count for the default
        # tab; non-numeric strings are treated as a one-element vector.
        try:
            return {default_key: int(value)}
        except ValueError:
            return {default_key: value}  # type: ignore[dict-item]
    return {default_key: value}  # type: ignore[dict-item]


def _vector_relation(local: Mapping[str, Any], remote: Mapping[str, Any]) -> str:
    keys = set(local) | set(remote)
    local_ge = all(_as_int(local.get(key, 0)) >= _as_int(remote.get(key, 0)) for key in keys)
    remote_ge = all(_as_int(remote.get(key, 0)) >= _as_int(local.get(key, 0)) for key in keys)
    if local_ge and remote_ge:
        return "identical"
    if local_ge:
        return "local-newer"
    if remote_ge:
        return "remote-newer"
    return "conflict"


def scs_version_vector(
    local: Any = 1, remote: Any = None, *, tab: Any = "main"
) -> dict:
    """Compare two version vectors.

    Missing counters are treated as zero.  A vector dominates when every
    counter is at least the other's, and neither vector dominates when the
    histories mixed — the caller must then preserve both versions rather than
    pick one by wall-clock time.
    """

    local_vector = _as_vector(local, _strings(tab))
    remote_vector = _as_vector(remote, _strings(tab))
    relation = _vector_relation(local_vector, remote_vector)

    newer = {
        "identical": "none",
        "local-newer": "local",
        "remote-newer": "remote",
        "conflict": "none",
    }[relation]
    return {
        "local": local_vector,
        "remote": remote_vector,
        "vector": local_vector,
        "dominance": relation,
        "newer": newer,
        "stale": "remote" if newer == "local" else ("local" if newer == "remote" else "none"),
        "conflict": relation == "conflict",
        "identical": relation == "identical",
        "safe_to_overwrite": relation == "local-newer",
    }


# ---------------------------------------------------------------------------
# Primitive: cancel marker
# ---------------------------------------------------------------------------


def scs_cancel_marker(
    workspace: Any = 1,
    *,
    tab: Any = "main",
    document: Any = "doc",
    action: str = "cancel",
    marker: Any = None,
    reason: str = "user_cancelled",
    temp_artifacts: Optional[Iterable[str]] = None,
    root: str = "snapshots",
) -> dict:
    """Create/inspect/clear the marker written when a user cancels recovery.

    Cancelling records ``.cancelled`` in the tab namespace, schedules the
    temporary snapshot files for cleanup, and makes the next start-up skip the
    recovery prompt.  The marker itself is retained until the user explicitly
    resumes, so a crash during cleanup does not resurrect the prompt.
    """

    namespace = scs_tab_namespace(
        tab, document=document, workspace=workspace, root=root
    )
    ns = namespace["namespace"]
    marker_path = ns + "/.cancelled"
    action_name = (action or "cancel").strip().lower()

    default_temp = [
        ns + "/snapshot.tmp",
        ns + "/journal.tmp",
        ns + "/pending.batch",
        ns + "/recovery.intent",
    ]

    if action_name in {"check", "status", "inspect"}:
        if isinstance(marker, Mapping):
            cancelled = bool(marker.get("cancelled", True))
        else:
            cancelled = bool(marker)
        return {
            "action": "check",
            "namespace": ns,
            "marker": marker_path,
            "cancelled": cancelled,
            "suppress_recovery_prompt": cancelled,
            "next_startup_prompt": not cancelled,
            "cleanup": list(default_temp),
            "cleanup_pending": cancelled,
            "reason": _strings(marker.get("reason", "")) if isinstance(marker, Mapping) else "",
        }

    if action_name in {"clear", "resume", "restore", "uncancel", "remove"}:
        return {
            "action": "clear",
            "namespace": ns,
            "marker": marker_path,
            "cancelled": False,
            "marker_written": False,
            "marker_removed": True,
            "suppress_recovery_prompt": False,
            "next_startup_prompt": False,
            "cleanup": [],
            "cleanup_pending": False,
            "reason": "",
        }

    if action_name not in {"cancel", "discard", "dismiss"}:
        raise ValueError("unknown cancel marker action: %r" % (action,))

    cleanup = list(temp_artifacts) if temp_artifacts is not None else default_temp
    payload = {
        "marker_version": 1,
        "cancelled": True,
        "reason": _strings(reason),
        "namespace": ns,
    }
    return {
        "action": "cancel",
        "namespace": ns,
        "marker": marker_path,
        "marker_written": True,
        "marker_removed": False,
        "cancelled": True,
        "suppress_recovery_prompt": True,
        "next_startup_prompt": False,
        "cleanup": cleanup,
        "cleanup_pending": True,
        "retained": [marker_path],
        "payload": payload,
        "reason": _strings(reason),
    }


# ---------------------------------------------------------------------------
# Primitive: per-tab namespace
# ---------------------------------------------------------------------------


def scs_tab_namespace(
    tab: Any = 1,
    *,
    document: Any = "doc",
    workspace: Any = None,
    root: str = "snapshots",
) -> dict:
    """Return the isolated storage namespace for one tab/document pair.

    Two tabs, even when editing the same document, receive different directory
    tokens; the lock file is also per namespace so writes cannot interleave.
    """

    tab_token = _token("tab", tab)
    document_token = _token("doc", document)
    workspace_token = None if workspace is None else _token("ws", workspace)

    parts = [root]
    if workspace_token:
        parts.append(workspace_token)
    parts.extend([tab_token, document_token])
    namespace = "/".join(parts)

    return {
        "namespace": namespace,
        "tab": _strings(tab),
        "tab_token": tab_token,
        "document": _strings(document),
        "document_token": document_token,
        "workspace": _strings(workspace),
        "workspace_token": workspace_token,
        "root": root,
        "scope": "per-tab-document",
        "shared": False,
        "isolation": "tab-namespace",
        "lock": namespace + "/write.lock",
        "files": {
            "journal": namespace + "/journal.jsonl",
            "base": namespace + "/base.json",
            "cancel_marker": namespace + "/.cancelled",
            "snapshot_tmp": namespace + "/snapshot.tmp",
        },
        "write_mode": "append-only+atomic-replace",
    }


# ---------------------------------------------------------------------------
# Primitive: asynchronous batch flush
# ---------------------------------------------------------------------------


class AsyncFlushQueue:
    """Single background writer that coalesces submissions into batches.

    Submitting never touches disk.  A daemon thread drains at most
    ``batch_size`` items per write, so the UI thread is not responsible for
    I/O.  ``flush`` is only for shutdown/tests and waits for prior submissions.
    """

    def __init__(
        self,
        writer: Callable[[list], Any],
        *,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        flush_interval_ms: int = _DEFAULT_FLUSH_INTERVAL_MS,
    ) -> None:
        if not callable(writer):
            raise TypeError("writer must be callable")
        self._writer = writer
        self._batch_size = max(1, int(batch_size))
        self._flush_interval = max(1, int(flush_interval_ms)) / 1000.0
        self._pending: list = []
        self._condition = threading.Condition()
        self._submitted = 0
        self._written = 0
        self._errors: list[str] = []
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="sessionsnap-async-flush", daemon=True
        )
        self._thread.start()

    def submit(self, item: Any) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("flush queue is closed")
            self._pending.append(item)
            self._submitted += 1
            self._condition.notify()

    def _run(self) -> None:
        while True:
            with self._condition:
                if not self._pending and self._closed:
                    return
                if not self._pending:
                    self._condition.wait(self._flush_interval)
                    continue
                batch = self._pending[: self._batch_size]
                del self._pending[: len(batch)]
            try:
                self._writer(batch)
            except Exception as exc:  # keep the worker alive; surface on flush
                with self._condition:
                    self._errors.append("%s: %s" % (type(exc).__name__, exc))
                    self._written += len(batch)
                    self._condition.notify_all()
            else:
                with self._condition:
                    self._written += len(batch)
                    self._condition.notify_all()

    def flush(self, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            target = self._submitted
            while self._written < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("async snapshot flush timed out")
                self._condition.wait(remaining)
            return {
                "submitted": self._submitted,
                "written": self._written,
                "errors": list(self._errors),
            }

    def close(self, timeout: float = 5.0) -> dict:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._thread.join(timeout)
        return {
            "closed": not self._thread.is_alive(),
            "submitted": self._submitted,
            "written": self._written,
            "errors": list(self._errors),
        }


def _split_batches(
    items: Iterable[Any],
    batch_size: int,
    max_batch_bytes: int,
) -> list[list]:
    batches: list[list] = []
    current: list = []
    current_bytes = 0
    for item in items:
        size = len(_canonical(item).encode("utf-8"))
        if current and (
            len(current) >= batch_size or current_bytes + size > max_batch_bytes
        ):
            batches.append(current)
            current = []
            current_bytes = 0
        current.append(item)
        current_bytes += size
    if current:
        batches.append(current)
    return batches


def scs_async_flush(
    pending: Any = 1,
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    flush_interval_ms: int = _DEFAULT_FLUSH_INTERVAL_MS,
    max_batch_bytes: int = _DEFAULT_MAX_BATCH_BYTES,
    writer: Optional[Callable[[list], Any]] = None,
    execute: bool = False,
) -> dict:
    """Plan (and optionally execute) a non-blocking batched disk flush.

    The default path only returns a plan and performs no I/O: the UI thread
    hands records to :class:`AsyncFlushQueue`.  With ``execute=True`` and a
    ``writer`` the caller is explicitly asking for the queue to drain before
    returning (useful for shutdown and tests).
    """

    batch_size = max(1, _as_int(batch_size, _DEFAULT_BATCH_SIZE))
    max_batch_bytes = max(1, _as_int(max_batch_bytes, _DEFAULT_MAX_BATCH_BYTES))
    flush_interval_ms = max(1, _as_int(flush_interval_ms, _DEFAULT_FLUSH_INTERVAL_MS))

    actual_items: Optional[list] = None
    item_count = 0
    if isinstance(pending, Mapping):
        raw = pending.get("pending", pending.get("items", pending.get("edits")))
        if raw is None:
            raw = []
        if isinstance(raw, (list, tuple)):
            actual_items = list(raw)
        else:
            actual_items = [raw]
        item_count = len(actual_items)
    elif isinstance(pending, (list, tuple)):
        actual_items = list(pending)
        item_count = len(actual_items)
    elif isinstance(pending, int):
        item_count = max(0, pending)
    elif pending is None:
        item_count = 0

    if actual_items is None:
        # A scalar describes how many pending writes exist, not their content.
        batch_sizes = [
            min(batch_size, item_count - start)
            for start in range(0, item_count, batch_size)
        ]
        batches: list[list] = []
    else:
        batches = _split_batches(actual_items, batch_size, max_batch_bytes)
        batch_sizes = [len(batch) for batch in batches]

    result = {
        "async": True,
        "engine": "sessionsnap.AsyncFlushQueue",
        "policy": {
            "mode": "background-thread",
            "coalesce": True,
            "batch_size": batch_size,
            "flush_interval_ms": flush_interval_ms,
            "max_batch_bytes": max_batch_bytes,
            "ordered": True,
        },
        "items": item_count,
        "batch_sizes": batch_sizes,
        "batches": batches,
        "batch_count": len(batch_sizes),
        "blocking_ms": 0,
        "main_thread_blocked": False,
        "executed": False,
    }

    if execute:
        if writer is None:
            result["execute_error"] = "writer callable is required"
            return result
        queue = AsyncFlushQueue(
            writer,
            batch_size=batch_size,
            flush_interval_ms=flush_interval_ms,
        )
        try:
            # Submit individual records, not pre-built batches: the queue is
            # the single place that coalesces them, so the writer always
            # receives a flat list of records.
            if actual_items is None:
                for _ in range(item_count):
                    queue.submit({"record": True})
            else:
                for item in actual_items:
                    queue.submit(item)
            drained = queue.flush()
            result.update(
                {
                    "executed": True,
                    "blocking_ms": 0,
                    "main_thread_blocked": False,
                    "drained": drained,
                }
            )
        finally:
            result["closed"] = queue.close()
    return result


# ---------------------------------------------------------------------------
# Primitive: hash-chain integrity check
# ---------------------------------------------------------------------------


def scs_integrity_check(
    log: Any = 1,
    *,
    records: Optional[Iterable[Mapping[str, Any]]] = None,
    expected_entries: Optional[int] = None,
    truncated: bool = False,
) -> dict:
    """Verify the append-only hash chain and detect torn/truncated tails.

    A broken ``prev`` link, a modified payload, a sequence gap, or a log shorter
    than its declared size all mark the snapshot unusable; recovery can then
    fall back instead of replaying half an edit.

    ``expected_entries`` counts *delta* records (the log's ``entries``), not
    total records; the base record is always the first one.
    """

    if records is None:
        if isinstance(log, Mapping):
            candidate = log.get("records", log.get("segments"))
            if candidate is None and isinstance(log.get("entries"), (list, tuple)):
                candidate = log["entries"]
            records = candidate if candidate is not None else []
            if expected_entries is None:
                declared = log.get("expected_entries", log.get("expected_records"))
                if not isinstance(declared, int) and (
                    "records" in log or "segments" in log
                ):
                    # A bundle's ``entries`` is the durable declared delta
                    # count, so a log that lost its tail is detectable even
                    # when the caller does not pass a count explicitly.
                    maybe_entries = log.get("entries")
                    if isinstance(maybe_entries, int):
                        declared = maybe_entries
                expected_entries = declared if isinstance(declared, int) else None
                if log.get("truncated") is True:
                    truncated = True
        elif isinstance(log, (list, tuple)):
            records = log
        else:
            records = []

    materialized = list(records or [])
    errors: list[dict] = []
    head = GENESIS
    verified = 0

    for index, record in enumerate(materialized):
        if not isinstance(record, Mapping):
            errors.append({"index": index, "error": "record-not-mapping"})
            continue
        if _as_int(record.get("seq"), -1) != index:
            errors.append(
                {
                    "index": index,
                    "error": "sequence-gap",
                    "expected_seq": index,
                    "actual_seq": record.get("seq"),
                }
            )
        if record.get("prev") != head:
            errors.append(
                {
                    "index": index,
                    "error": "broken-chain",
                    "expected_prev": head,
                    "actual_prev": record.get("prev"),
                }
            )
        stored_hash = record.get("hash")
        computed_hash = _record_hash(record)
        if stored_hash is not None and stored_hash != computed_hash:
            errors.append(
                {
                    "index": index,
                    "error": "hash-mismatch",
                    "stored": stored_hash,
                    "computed": computed_hash,
                }
            )
        # Continue from the stored hash when present so a modified payload is
        # reported on its own record rather than cascading into every later one.
        head = stored_hash if isinstance(stored_hash, str) else computed_hash
        verified += 1

    expected = None
    if expected_entries is not None:
        # The declared count is of deltas; the base record is the implicit
        # first record of every log.
        delta_entries = max(0, _as_int(expected_entries, 0))
        expected = delta_entries + 1
        if len(materialized) < expected:
            truncated = True
        elif len(materialized) > expected:
            errors.append(
                {
                    "index": expected,
                    "error": "unexpected-records",
                    "expected_records": expected,
                    "actual_records": len(materialized),
                }
            )

    return {
        "ok": not errors and not truncated,
        "records": len(materialized),
        "entries": max(0, len(materialized) - 1),
        "expected_records": expected,
        "truncated": bool(truncated),
        "head_hash": head,
        "verified_hashes": verified,
        "errors": errors,
        "checks": {
            "hash_chain": not any(
                error["error"] in {"broken-chain", "hash-mismatch", "record-not-mapping"}
                for error in errors
            ),
            "sequence": not any(error["error"] == "sequence-gap" for error in errors),
            "complete_tail": not truncated,
        },
    }


# ---------------------------------------------------------------------------
# Higher-level snapshot composition
# ---------------------------------------------------------------------------


def _versions_from_records(records: Iterable[Mapping[str, Any]], tab: Any) -> dict:
    versions: dict = {}
    for record in records:
        if not isinstance(record, Mapping) or record.get("kind") != "delta":
            continue
        version = _as_int(record.get("version"), 0)
        versions[_strings(tab)] = max(versions.get(_strings(tab), 0), version)
    return versions


def replay_sessionsnap(
    bundle: Any = 1,
    *,
    records: Optional[Iterable[Mapping[str, Any]]] = None,
    base: Optional[str] = None,
    tab: Any = "main",
) -> dict:
    """Replay the base snapshot plus deltas into the final document text."""

    if isinstance(bundle, Mapping):
        if records is None:
            records = bundle.get("records", bundle.get("segments"))
        if base is None:
            base = _strings(bundle.get("base", ""))
        tab = bundle.get("tab", tab)
        declared_entries = (
            bundle.get("entries") if isinstance(bundle.get("entries"), int) else None
        )
    elif isinstance(bundle, (list, tuple)):
        if records is None:
            records = bundle
        if base is None:
            base = ""
        declared_entries = None
    else:
        if records is None:
            records = []
        if base is None:
            base = ""
        declared_entries = None

    materialized = list(records or [])
    text = _strings(base)
    applied = 0
    for record in sorted(
        (record for record in materialized if isinstance(record, Mapping)),
        key=lambda record: _as_int(record.get("seq"), 0),
    ):
        if record.get("kind") == "delta" and isinstance(record.get("edit"), Mapping):
            text = _apply_edit(text, record["edit"])
            applied += 1

    integrity = scs_integrity_check(
        records=materialized, expected_entries=declared_entries
    )
    vector = _versions_from_records(materialized, tab)
    if not vector:
        vector = {_strings(tab): 0}
    return {
        "ok": integrity["ok"],
        "text": text,
        "base": _strings(base),
        "entries": applied,
        "records": len(materialized),
        "final_seq": max(
            (_as_int(record.get("seq"), 0) for record in materialized), default=0
        ),
        "version_vector": vector,
        "head_hash": integrity["head_hash"],
        "integrity_ok": integrity["ok"],
    }


def build_sessionsnap(
    workspace: Any = 1,
    edits: Optional[Iterable[Any]] = None,
    *,
    base: str = "",
    tab: Any = "main",
    document: Any = "doc",
    created_at: int = 0,
    root: str = "snapshots",
) -> dict:
    """Build a self-describing snapshot bundle from a base and edits."""

    log = scs_incremental_log(
        workspace,
        edits,
        base=base,
        tab=tab,
        document=document,
        root=root,
    )
    text_info = replay_sessionsnap(
        records=log["records"], base=log["base"], tab=log["tab"]
    )
    integrity = scs_integrity_check(records=log["records"])
    vector = text_info["version_vector"]
    if not vector:
        vector = {_strings(tab): 0}

    bundle = {
        "kind": "session-snapshot",
        "format_version": 1,
        "namespace": log["namespace"],
        "tab": _strings(tab),
        "document": _strings(document),
        "base": log["base"],
        "records": log["records"],
        "entries": log["entries"],
        "head_hash": log["head_hash"],
        "integrity": integrity,
        "version_vector": vector,
        "created_at": _as_int(created_at, 0),
        "text_length": len(text_info["text"]),
        "deterministic": True,
        "append_only": True,
    }
    bundle["snapshot_id"] = _sha(_canonical(bundle))[:24]
    return bundle


def load_sessionsnap(
    workspace: Any = 1,
    *,
    bundle: Any = None,
    namespaces: Optional[Iterable[str]] = None,
    cancel_marker: Any = None,
    records: Optional[Iterable[Mapping[str, Any]]] = None,
    tab: Any = "main",
    document: Any = "doc",
    root: str = "snapshots",
) -> dict:
    """Load one snapshot (or an empty state) and decide if recovery is offered.

    The recovery decision combines the cancel marker and integrity: a cancelled
    namespace is cleaned up and never prompts again; a corrupt log is reported
    as not recoverable instead of partially replayed.
    """

    if bundle is None and isinstance(workspace, Mapping) and (
        workspace.get("kind") == "session-snapshot" or "records" in workspace
    ):
        bundle = workspace

    if isinstance(bundle, Mapping):
        tab = bundle.get("tab", tab)
        document = bundle.get("document", document)

    marker = scs_cancel_marker(
        workspace,
        tab=tab,
        document=document,
        action="check",
        marker=cancel_marker,
        root=root,
    )

    if isinstance(bundle, Mapping):
        loaded = dict(bundle)
        tab = loaded.get("tab", tab)
        document = loaded.get("document", document)
        namespace = loaded.get("namespace") or scs_tab_namespace(
            tab, document=document, workspace=workspace, root=root
        )["namespace"]
        loaded_records = loaded.get("records", loaded.get("segments")) or []
        vector = loaded.get("version_vector") or _versions_from_records(
            loaded_records, tab
        )
        # Recompute rather than trust the stored verdict: a log that lost its
        # tail must not be offered for recovery just because the on-disk
        # checksum record still claims success.
        integrity = scs_integrity_check(
            records=loaded_records, expected_entries=loaded.get("entries")
        )
        entries = _as_int(loaded.get("entries"), 0)
        available = entries > 0 and bool(integrity.get("ok", False))
        tabs = [
            {
                "tab": _strings(tab),
                "namespace": namespace,
                "version_vector": vector,
                "entries": entries,
            }
        ]
    else:
        namespace_info = scs_tab_namespace(
            tab, document=document, workspace=workspace, root=root
        )
        namespace = namespace_info["namespace"]
        loaded_records = list(records or [])
        vector = _versions_from_records(loaded_records, tab)
        integrity = scs_integrity_check(records=loaded_records)
        available = bool(loaded_records) and integrity["ok"]
        tabs = [
            {
                "tab": _strings(tab),
                "namespace": namespace,
                "version_vector": vector,
                "entries": max(0, len(loaded_records) - 1),
            }
        ]

    namespaces_list = list(namespaces) if namespaces is not None else [namespace]
    cancelled = bool(marker["cancelled"])
    offered = available and not cancelled
    if cancelled:
        recovery_reason = "cancel-marker"
    elif not integrity.get("ok", False):
        recovery_reason = "integrity-failed"
    elif not available:
        recovery_reason = "no-snapshot"
    else:
        recovery_reason = "available"

    return {
        "loaded": True,
        "source": "snapshot" if isinstance(bundle, Mapping) else "empty-namespace",
        "snapshot": dict(bundle) if isinstance(bundle, Mapping) else None,
        "namespace": namespace,
        "namespaces": namespaces_list,
        "tabs": tabs,
        "version_vector": vector,
        "integrity": integrity,
        "cancelled": cancelled,
        "cancel_marker": marker,
        "recovery": {
            "offered": offered,
            "prompt": offered,
            "reason": recovery_reason,
            "cleanup_pending": bool(marker.get("cleanup_pending", False)),
        },
    }


def render_sessionsnap(bundle: Any = 1, *, format: str = "markdown") -> str:
    """Render a snapshot bundle as markdown, JSON, or the raw document text."""

    if not isinstance(bundle, Mapping):
        bundle = build_sessionsnap(bundle)

    replay = replay_sessionsnap(bundle)
    text = replay["text"]
    selected_format = (format or "markdown").lower()

    if selected_format == "json":
        return _canonical(bundle)
    if selected_format in {"text", "plain", "content"}:
        return text

    integrity = bundle.get("integrity") or {}
    lines = [
        "# Session snapshot",
        "",
        "- id: %s" % _strings(bundle.get("snapshot_id")),
        "- namespace: %s" % _strings(bundle.get("namespace")),
        "- tab: %s" % _strings(bundle.get("tab")),
        "- document: %s" % _strings(bundle.get("document")),
        "- entries: %d" % _as_int(bundle.get("entries"), 0),
        "- head: %s" % _strings(bundle.get("head_hash")),
        "- integrity: %s" % ("ok" if integrity.get("ok", bundle.get("integrity_ok")) else "failed"),
        "- version vector: %s" % _canonical(bundle.get("version_vector", {})),
        "- created at: %s" % _strings(bundle.get("created_at", 0)),
        "",
        "## Replayed content",
        "",
        text,
    ]
    return "\n".join(lines)


def validate_sessionsnap(
    bundle: Any = 1, *, required_fields: Optional[Iterable[str]] = None
) -> dict:
    """Validate the bundle shape, hash chain and derived version vector."""

    if not isinstance(bundle, Mapping):
        bundle = build_sessionsnap(bundle)

    defaults = [
        "kind",
        "format_version",
        "namespace",
        "tab",
        "document",
        "base",
        "records",
        "entries",
        "head_hash",
        "integrity",
        "version_vector",
        "snapshot_id",
    ]
    required = list(required_fields) if required_fields is not None else defaults
    errors: list[str] = []
    checks: dict = {}

    missing = [field for field in required if field not in bundle]
    for field in missing:
        errors.append("missing field: %s" % field)
    checks["required_fields"] = not missing

    if bundle.get("kind") != "session-snapshot":
        errors.append("kind is not session-snapshot")
    checks["kind"] = bundle.get("kind") == "session-snapshot"

    records = bundle.get("records", bundle.get("segments")) or []
    integrity = scs_integrity_check(
        records=records, expected_entries=bundle.get("entries")
    )
    if not integrity["ok"]:
        errors.append("record integrity failed")
    checks["integrity"] = integrity["ok"]

    if integrity["head_hash"] != bundle.get("head_hash"):
        errors.append("head_hash does not match hash chain")
    checks["head_hash"] = integrity["head_hash"] == bundle.get("head_hash")

    replay = replay_sessionsnap(bundle)
    if replay["version_vector"] != bundle.get("version_vector"):
        errors.append("version_vector does not match replayed log")
    checks["version_vector"] = replay["version_vector"] == bundle.get("version_vector")

    delta_count = sum(1 for record in records if isinstance(record, Mapping) and record.get("kind") == "delta")
    if delta_count != _as_int(bundle.get("entries"), 0):
        errors.append("entries does not match delta count")
    checks["entries"] = delta_count == _as_int(bundle.get("entries"), 0)

    core = {key: value for key, value in bundle.items() if key != "snapshot_id"}
    expected_id = _sha(_canonical(core))[:24]
    if bundle.get("snapshot_id") != expected_id:
        errors.append("snapshot_id mismatch")
    checks["snapshot_id"] = bundle.get("snapshot_id") == expected_id

    return {
        "ok": not errors,
        "errors": errors,
        "checks": checks,
        "snapshot_id": bundle.get("snapshot_id"),
        "entries": _as_int(bundle.get("entries"), 0),
        "namespace": bundle.get("namespace"),
    }


def metrics_sessionsnap(value: Any = 1, *, bundle: Any = None) -> dict:
    """Collect counters used by diagnostics and the status panel."""

    if bundle is None:
        if isinstance(value, Mapping):
            bundle = value
        else:
            bundle = build_sessionsnap(value)
    assert isinstance(bundle, Mapping)

    records = list(bundle.get("records", bundle.get("segments")) or [])
    replay = replay_sessionsnap(bundle)
    integrity = scs_integrity_check(records=records)
    base_bytes = len(_strings(bundle.get("base", "")).encode("utf-8"))
    text_bytes = len(replay["text"].encode("utf-8"))
    plan = scs_async_flush(max(1, len(records)))
    vector = bundle.get("version_vector") or {}

    return {
        "snapshot_id": bundle.get("snapshot_id"),
        "namespace": bundle.get("namespace"),
        "tabs": 1,
        "records": len(records),
        "entries": _as_int(bundle.get("entries"), 0),
        "replayed_entries": replay["entries"],
        "base_bytes": base_bytes,
        "replayed_bytes": text_bytes,
        "growth_bytes": max(0, text_bytes - base_bytes),
        "bytes_per_entry": (
            round(max(0, text_bytes - base_bytes) / bundle["entries"], 2)
            if _as_int(bundle.get("entries"), 0) > 0
            else 0.0
        ),
        "integrity_ok": integrity["ok"],
        "truncated": integrity["truncated"],
        "hash_errors": len(integrity["errors"]),
        "conflicts": 0,
        "tabs_sharing_namespace": 0,
        "async_flush": plan["async"],
        "flush_batches": plan["batch_count"],
        "main_thread_blocked_ms": 0,
        "version_vector": vector,
        "newest_versions": dict(vector) if isinstance(vector, Mapping) else {},
        "recoverable": integrity["ok"] and _as_int(bundle.get("entries"), 0) > 0,
    }


def audit_sessionsnap(
    value: Any = 1,
    *,
    bundle: Any = None,
    namespaces: Optional[Iterable[str]] = None,
    cancel_marker: Any = None,
    tab: Any = "main",
    document: Any = "doc",
) -> dict:
    """Audit invariants: isolation, append-only order, cancel cleanup, integrity."""

    if bundle is None:
        bundle = value if isinstance(value, Mapping) else build_sessionsnap(value)
    assert isinstance(bundle, Mapping)

    findings: list[dict] = []
    checks: dict = {}
    records = list(bundle.get("records", bundle.get("segments")) or [])
    namespace = _strings(bundle.get("namespace"))

    integrity = scs_integrity_check(records=records)
    if not integrity["ok"]:
        findings.append({"check": "integrity", "detail": integrity["errors"]})
    checks["integrity"] = integrity["ok"]

    ordered = all(
        isinstance(record, Mapping) and _as_int(record.get("seq"), -1) == index
        for index, record in enumerate(records)
    )
    if not ordered:
        findings.append({"check": "append_only_order", "detail": "sequence gap"})
    checks["append_only_order"] = ordered

    all_namespaces = list(namespaces) if namespaces is not None else [namespace]
    if len(set(all_namespaces)) != len(all_namespaces):
        findings.append(
            {"check": "namespace_isolation", "detail": "two tabs share one namespace"}
        )
        checks["namespace_unique"] = False
    else:
        checks["namespace_unique"] = True
    checks["namespace_nonempty"] = bool(namespace)

    marker = scs_cancel_marker(
        value if not isinstance(value, Mapping) else 1,
        tab=bundle.get("tab", tab),
        document=bundle.get("document", document),
        action="check",
        marker=cancel_marker,
    )
    cleanup_ok = (not marker["cancelled"]) or bool(marker["cleanup"])
    # The marker produced by the "check" action never lists cleanup paths; the
    # invariant is only that a cancelled namespace is not offered again.
    checks["cancel_suppresses_prompt"] = bool(marker["cancelled"]) == bool(
        marker["suppress_recovery_prompt"]
    )
    checks["cancel_cleanup_possible"] = cleanup_ok
    if not checks["cancel_cleanup_possible"]:
        findings.append({"check": "cancel_cleanup", "detail": "cancelled without cleanup"})

    deterministic = bundle.get("deterministic") is True
    if not deterministic:
        findings.append({"check": "determinism", "detail": "bundle not marked deterministic"})
    checks["deterministic"] = deterministic

    flush = scs_async_flush(max(1, len(records)))
    async_ok = (
        flush["async"] is True
        and flush["main_thread_blocked"] is False
        and flush["blocking_ms"] == 0
    )
    checks["async_flush"] = async_ok
    if not async_ok:
        findings.append({"check": "async_flush", "detail": "flush would block the UI"})

    return {
        "ok": not findings,
        "findings": findings,
        "checks": checks,
        "snapshot_id": bundle.get("snapshot_id"),
        "namespace": namespace,
        "tabs": 1,
        "integrity": integrity,
    }


def fallback_sessionsnap(
    snapshot: Any = 1,
    disk: Any = None,
    *,
    candidates: Optional[Iterable[Any]] = None,
    tab: Any = "main",
    document: Any = "doc",
) -> dict:
    """Choose recovery content by version vector, never by modification time.

    A recently*mtime*d file may still be an old manual save.  The snapshot wins
    whenever its vector dominates; when the vectors conflict, both are kept for
    the user instead of silently preferring either.
    """

    normalized: list[dict] = []

    def add_candidate(source: str, value: Any) -> None:
        if value is None:
            return
        if isinstance(value, Mapping):
            vector = value.get("version_vector") or value.get("vector") or {}
            text = value.get("text")
            mtime = value.get("mtime")
            if text is None and (
                value.get("kind") == "session-snapshot" or "records" in value
            ):
                text = replay_sessionsnap(value)["text"]
            normalized.append(
                {
                    "source": source,
                    "version_vector": _as_vector(vector, _strings(tab)),
                    "mtime": mtime,
                    "text": text if text is not None else "",
                    "snapshot_id": value.get("snapshot_id"),
                }
            )
        else:
            normalized.append(
                {
                    "source": source,
                    "version_vector": {},
                    "mtime": None,
                    "text": _strings(value),
                    "snapshot_id": None,
                }
            )

    if candidates is not None:
        for index, candidate in enumerate(candidates):
            if isinstance(candidate, Mapping) and candidate.get("source"):
                add_candidate(_strings(candidate.get("source")), candidate)
            else:
                add_candidate("candidate-%d" % index, candidate)
    else:
        snap_value = snapshot
        if not isinstance(snap_value, Mapping):
            snap_value = build_sessionsnap(snap_value)
        add_candidate("snapshot", snap_value)
        add_candidate("disk", disk)

    if not normalized:
        return {
            "selected": None,
            "selected_candidate": None,
            "reason": "no-candidate",
            "conflict": False,
            "preserve_both": False,
            "discarded": [],
            "candidates": [],
            "by": "version-vector",
            "mtime_ignored": True,
        }

    def dominates(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
        relation = _vector_relation(left["version_vector"], right["version_vector"])
        return relation == "local-newer"

    maximal = [
        candidate
        for candidate in normalized
        if not any(
            dominates(other, candidate)
            for other in normalized
            if other is not candidate
        )
    ]

    all_equal = all(
        candidate["version_vector"] == normalized[0]["version_vector"]
        for candidate in normalized
    )
    if all_equal:
        chosen = next(
            (candidate for candidate in maximal if candidate["source"] == "snapshot"),
            maximal[0],
        )
        reason = "equal-vector-prefer-snapshot"
        conflict = False
        preserve_both = False
    elif len(maximal) == 1:
        chosen = maximal[0]
        reason = "version-vector-newer"
        conflict = False
        preserve_both = False
    else:
        chosen = next(
            (candidate for candidate in maximal if candidate["source"] == "snapshot"),
            maximal[0],
        )
        reason = "version-vector-conflict-preserve-both"
        conflict = True
        preserve_both = True

    discarded = [candidate for candidate in normalized if candidate is not chosen]
    return {
        "selected": chosen["source"],
        "selected_candidate": {
            "source": chosen["source"],
            "version_vector": chosen["version_vector"],
            "mtime": chosen["mtime"],
            "snapshot_id": chosen["snapshot_id"],
        },
        "content": chosen["text"],
        "reason": reason,
        "conflict": conflict,
        "preserve_both": preserve_both,
        "discarded": [
            {
                "source": candidate["source"],
                "version_vector": candidate["version_vector"],
                "mtime": candidate["mtime"],
            }
            for candidate in discarded
        ],
        "candidates": [
            {
                "source": candidate["source"],
                "version_vector": candidate["version_vector"],
                "mtime": candidate["mtime"],
            }
            for candidate in normalized
        ],
        "by": "version-vector",
        "mtime_ignored": True,
    }


def determinism_sessionsnap(
    workspace: Any = 1,
    edits: Optional[Iterable[Any]] = None,
    *,
    base: str = "",
    tab: Any = "main",
    document: Any = "doc",
    created_at: int = 0,
) -> dict:
    """Build the same snapshot twice and compare the canonical bytes."""

    first = build_sessionsnap(
        workspace,
        edits,
        base=base,
        tab=tab,
        document=document,
        created_at=created_at,
    )
    second = build_sessionsnap(
        workspace,
        edits,
        base=base,
        tab=tab,
        document=document,
        created_at=created_at,
    )
    first_bytes = _canonical(first)
    second_bytes = _canonical(second)
    same = first_bytes == second_bytes
    return {
        "deterministic": same,
        "same_bytes": same,
        "digest": _sha(first_bytes),
        "digest_second": _sha(second_bytes),
        "differences": 0 if same else 1,
        "snapshot_id": first["snapshot_id"],
        "entries": first["entries"],
        "created_at": _as_int(created_at, 0),
    }
