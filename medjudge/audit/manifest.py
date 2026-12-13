"""Immutable RunManifest, content-addressed cache, and public-safe report sanitizer."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from medjudge.audit.adapters import AuditItem, AuditPrediction
from medjudge.tier2.prompts import TIER2_PROMPT_VERSION

FORBIDDEN_REPORT_KEYS = frozenset(
    {
        "source_abstract",
        "reference_context",
        "candidate_response",
        "llm_candidate",
        "clinical_note",
        "clinical_question",
        "rationale",
        "notes",
    }
)

_SECRET_RE = re.compile(
    r"(\bsk-[A-Za-z0-9_-]{16,}|\bhf_[A-Za-z0-9]{16,}|\bghp_[A-Za-z0-9]{16,}"
    r"|\bAIza[0-9A-Za-z_-]{20,}|API_KEY=)"
)


def compute_dataset_sha256(items: Sequence[AuditItem]) -> str:
    """Compute a deterministic SHA-256 over canonical AuditItem payloads."""
    h = hashlib.sha256()
    for item in items:
        h.update(item.model_dump_json().encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def compute_cache_key(
    dataset_sha256: str,
    adapter_fingerprint: str,
    prompt_version: str = TIER2_PROMPT_VERSION,
) -> str:
    """Compute content-addressed cache key from dataset, adapter, and prompt version."""
    raw = f"{dataset_sha256}|{adapter_fingerprint}|{prompt_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ContentAddressedAuditCache:
    """On-disk JSON cache keyed by SHA-256(dataset + adapter + prompt_version)."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path_for(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def get(self, cache_key: str) -> list[AuditPrediction] | None:
        path = self._path_for(cache_key)
        if not path.exists():
            self.misses += 1
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.hits += 1
        return [AuditPrediction.model_validate(item) for item in raw]

    def put(self, cache_key: str, predictions: Sequence[AuditPrediction]) -> Path:
        path = self._path_for(cache_key)
        payload = [p.model_dump(mode="json") for p in predictions]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


class RunManifest(BaseModel):
    """Immutable provenance manifest attached to every v0.3 audit run."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    utc_timestamp: str
    git_sha: str
    git_dirty: bool
    dataset_sha256: str
    adapter_name: str
    adapter_fingerprint: str
    served_models: list[str]
    prompt_version: str
    canary_passed: bool | None = None
    torch_imported_during_eval: bool = False


def _git_status_snapshot() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--short"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return sha, dirty
    except Exception:  # noqa: BLE001
        return "unknown", False


def create_run_manifest(
    *,
    dataset_sha256: str,
    adapter_name: str,
    adapter_fingerprint: str,
    served_models: Sequence[str],
    prompt_version: str = TIER2_PROMPT_VERSION,
    canary_passed: bool | None = None,
) -> RunManifest:
    """Create an immutable RunManifest recording current git state and torch status."""
    git_sha, git_dirty = _git_status_snapshot()
    return RunManifest(
        run_id=str(uuid.uuid4()),
        utc_timestamp=datetime.now(UTC).isoformat(),
        git_sha=git_sha,
        git_dirty=git_dirty,
        dataset_sha256=dataset_sha256,
        adapter_name=adapter_name,
        adapter_fingerprint=adapter_fingerprint,
        served_models=sorted({str(m) for m in served_models if m}),
        prompt_version=prompt_version,
        canary_passed=canary_passed,
        torch_imported_during_eval=("torch" in sys.modules),
    )


def assert_public_safe_report(report: Any) -> None:
    """Raise ValueError if a report contains forbidden clinical text keys or secret patterns."""
    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k) in FORBIDDEN_REPORT_KEYS:
                    raise ValueError(f"Public-safety violation: forbidden key '{path}.{k}'")
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, str):
            m = _SECRET_RE.search(node)
            if m:
                raise ValueError(f"Public-safety violation: secret pattern near '{path}'")

    _walk(report, "root")


def sanitize_public_report(report: dict[str, Any]) -> dict[str, Any]:
    """Strip forbidden raw prose keys recursively and validate zero secrets remain."""
    def _clean(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                k: _clean(v)
                for k, v in node.items()
                if str(k) not in FORBIDDEN_REPORT_KEYS
            }
        if isinstance(node, list):
            return [_clean(x) for x in node]
        return node

    cleaned = _clean(report)
    assert_public_safe_report(cleaned)
    return cleaned
