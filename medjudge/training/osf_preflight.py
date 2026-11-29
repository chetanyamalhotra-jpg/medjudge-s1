"""Cryptographic SHA-256 pre-flight verification against the locked OSF preregistration."""

from __future__ import annotations

import hashlib
from pathlib import Path

OSF_DOI = "https://doi.org/10.17605/OSF.IO/JZDVN"
PREREG_COMMIT = "d01c5518e79fbac11dd701eaa580d2460bbf9120"

LOCKED_OSF_SHA256: dict[str, str] = {
    "data/processed_g2_tier_a/d_train_g2.jsonl": "fa29ef7a521bd1f13f1d2740889849688ef291c2c1d730cb9035842a96cc24a8",
    "data/processed_g2_tier_a/d_val_g2.jsonl": "a0d7b916f95cac5848ac9f1207d08ccc4291673b6328c2a9ad1b5ee6beb1564f",
    "data/processed_g2_tier_a/d_t_g2.jsonl": "142cd0d9f41a0859db5a211ad2907a5b46956cae07c7ae3b426daab6727c2dbc",
    "data/processed_g2_tier_a/d_tau_g2.jsonl": "693f4feee55eac7089c50ff8263cb4d64bf572622dfde0efd135eb0a9ab429ea",
    "data/holdout/g2_tier_a_confirmatory_test.jsonl": "02ff57f6c255758fc4f399b498b88bb696d146f656f00949ed61af7be94de693",
    "data/processed_g2_tier_a/ingestion_manifest_g2_tier_a.json": "4773c5a59134b06fb3fb60409c7469fe4a99f477300d0e51a5f4fe239c7127c9",
}


def compute_file_sha256(path: str | Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_osf_sha256_preflight(root: str | Path = ".") -> dict[str, str]:
    """Assert every OSF-preregistered split and holdout matches its locked SHA-256 digest."""
    base = Path(root)
    verified: dict[str, str] = {}
    mismatches: list[str] = []
    for rel, expected in LOCKED_OSF_SHA256.items():
        fpath = base / rel
        if not fpath.exists():
            mismatches.append(f"MISSING: {rel}")
            continue
        actual = compute_file_sha256(fpath)
        verified[rel] = actual
        if actual != expected:
            mismatches.append(f"MISMATCH: {rel} expected={expected} actual={actual}")
    if mismatches:
        raise RuntimeError("OSF SHA-256 pre-flight check failed:\n" + "\n".join(mismatches))
    return verified
