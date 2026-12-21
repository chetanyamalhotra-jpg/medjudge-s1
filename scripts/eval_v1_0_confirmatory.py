"""Guarded single-pass confirmatory harness for MedJudge-S1 v1.0.0-rc1.

Modes:
  --dry-run (default): Verifies locked module SHA-256 checksums, RTX 3050 CUDA availability,
    input file existence, and virgin holdout SHA-256 WITHOUT reading any confirmatory labels
    or running model inference. Exits cleanly with DRY_RUN_OK.
  --execute-single-pass --confirm-osf-locked: Executes the single-pass evaluation across
    Primary Virgin Holdout and Secondary Paired Historical Replay (NOT run in Phase 9A).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from medjudge.audit.manifest import assert_public_safe_report

BUNDLE_PATH = Path("artifacts/v1_0_prereg/v1_0_policy_bundle.json")
VIRGIN_PATH = Path("data/confirmatory_v1/virgin_clinical_safety_holdout_v1.jsonl")
G2_CONF_PATH = Path("data/holdout/g2_tier_a_confirmatory_test.jsonl")
H4_GOLD_PATH = Path("data/gold/h4_provisional_gold_v02.jsonl")
OUT_DIR = Path("artifacts/v1_0_confirmatory")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_dry_run(bundle_path: Path = BUNDLE_PATH) -> dict[str, Any]:
    """Verify bundle integrity, module SHA-256s, virgin SHA-256, and GPU availability."""
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing policy bundle: {bundle_path}")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    # 1. Module SHA-256 lock check
    mod_hashes = bundle.get("module_sha256", {})
    for rel_p, exp_h in mod_hashes.items():
        fp = Path(rel_p)
        if not fp.exists():
            raise FileNotFoundError(f"Locked module missing: {rel_p}")
        act_h = _sha256_file(fp)
        if act_h != exp_h:
            raise ValueError(f"Module SHA-256 mismatch for {rel_p}: expected {exp_h}, got {act_h}")

    # 2. Virgin holdout SHA-256 check (NEVER parses labels)
    vh = bundle.get("virgin_holdout", {})
    v_path = Path(vh.get("path", str(VIRGIN_PATH)))
    if not v_path.exists():
        raise FileNotFoundError(f"Virgin holdout missing: {v_path}")
    v_sha = _sha256_file(v_path)
    if v_sha != vh.get("sha256"):
        raise ValueError(f"Virgin holdout SHA-256 mismatch: expected {vh.get('sha256')}, got {v_sha}")

    # 3. Historical file existence check (NEVER opens or reads labels)
    hist_exists = {
        "g2_tier_a_confirmatory_test": G2_CONF_PATH.exists(),
        "h4_provisional_gold_v02": H4_GOLD_PATH.exists(),
    }

    # 4. CUDA pre-flight check (strictly inside scripts/, zero torch in medjudge/)
    import torch  # noqa: PLC0415

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None

    result = {
        "status": "DRY_RUN_OK",
        "policy_version": bundle.get("policy_version"),
        "parent_osf_doi": bundle.get("parent_osf_doi"),
        "n_modules_verified": len(mod_hashes),
        "virgin_holdout_sha256": v_sha,
        "historical_files_present": hist_exists,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "confirmatory_labels_read": False,
        "inference_executed": False,
    }
    assert_public_safe_report(result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MedJudge-S1 v1.0.0-rc1 confirmatory harness.")
    parser.add_argument("--dry-run", action="store_true", help="Verify hashes & GPU without peeking.")
    parser.add_argument("--execute-single-pass", action="store_true", help="Run single-pass evaluation.")
    parser.add_argument("--confirm-osf-locked", action="store_true", help="Required safety confirmation.")
    parser.add_argument("--policy-bundle", type=Path, default=BUNDLE_PATH)
    args = parser.parse_args(argv)

    if args.execute_single_pass:
        if not args.confirm_osf_locked:
            print(
                "REFUSED: --execute-single-pass requires --confirm-osf-locked after OSF addendum timestamp.",
                file=sys.stderr,
            )
            return 2
        raise NotImplementedError(
            "Single-pass confirmatory execution is intentionally locked in Phase 9A (run in Phase 9B after OSF timestamp)."
        )

    res = run_dry_run(args.policy_bundle)
    print(json.dumps(res, indent=2))
    print("DRY_RUN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
