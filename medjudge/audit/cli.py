"""Unified CLI (`python -m medjudge.audit` / `medjudge-audit`) for v0.3 audit suites."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from medjudge.audit.adapters import (
    AuditItem,
    CascadeAdapter,
    JudgeAdapter,
    LocalOnnxAdapter,
    Tier2Adapter,
    WindowedOnnxAdapter,
)
from medjudge.audit.counterfactuals import load_counterfactual_cases_jsonl
from medjudge.audit.runner import AuditSuiteRunner
from medjudge.schemas.models import Verdict
from medjudge.tier2.client import OpenAICompatibleJudgeClient, Tier2Config

V032_SCALAR_T: float = 0.868752
INVALID_PENDING_RERUN_POLICIES: frozenset[str] = frozenset(
    {"v0.4.0", "v0.5.0", "v0.6.0", "v0.7.0", "v1.0.0-rc1"}
)
ALLOWED_CLI_POLICIES: tuple[str, ...] = (
    "v0.3.2",
    "v0.4.0",
    "v0.5.0",
    "v0.6.0",
    "v0.7.0",
    "v1.0.0-rc1",
)
V032_ESCALATION_REASON: str = "v0.3.2_certified_abstention_0pct"


def _enforce_v032_full_escalation(args: argparse.Namespace) -> None:
    if getattr(args, "tau_pass", None) is not None or getattr(args, "tau_fail", None) is not None:
        print(
            "Note: '--tau-pass'/'--tau-fail' are disabled under policy 'v0.3.2' "
            "(0% certified local coverage); enforcing tau_pass=None, tau_fail=None "
            "so every item escalates to Tier 2.",
            file=sys.stderr,
        )
    args.tau_pass = None
    args.tau_fail = None


def _build_tier2_adapter(args: argparse.Namespace) -> Tier2Adapter | None:
    if args.dry_run or args.provider not in ("deepseek", "openai"):
        return None
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing API key in environment variable {args.api_key_env} "
            "(or pass --dry-run)."
        )
    if args.provider == "deepseek":
        cfg = Tier2Config.deepseek_flash(
            api_key=api_key,
            thinking=not args.no_thinking,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        cfg = Tier2Config(base_url=args.base_url, api_key=api_key, model=args.model)
    return Tier2Adapter(OpenAICompatibleJudgeClient(cfg))


def _load_items_jsonl(path: Path) -> list[AuditItem]:
    items: list[AuditItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            obj = json.loads(line)
            if "item_id" in obj:
                lbl = obj.get("label") or obj.get("verdict")
                items.append(
                    AuditItem(
                        item_id=str(obj["item_id"]),
                        criterion_id=str(obj.get("criterion_id", "s2_medhallu_grounding")),
                        reference_context=str(
                            obj.get("reference_context") or obj.get("source_abstract") or ""
                        ),
                        clinical_question=str(obj.get("clinical_question") or ""),
                        candidate_response=str(
                            obj.get("candidate_response") or obj.get("llm_candidate") or ""
                        ),
                        clinical_note=str(obj.get("clinical_note") or ""),
                        label=Verdict(str(lbl).upper()) if lbl else None,
                        entity_id=str(obj["entity_id"]) if obj.get("entity_id") else None,
                        corpus=str(obj.get("corpus", "unknown")),
                        source_tag=str(obj.get("source_tag", "default")),
                    )
                )
            else:
                items.append(
                    AuditItem(
                        item_id=str(obj.get("record_id", f"item_{idx}")),
                        reference_context=str(obj.get("text", "")),
                        label=Verdict(str(obj["label"]).upper()) if obj.get("label") else None,
                        entity_id=str(obj["entity_id"]) if obj.get("entity_id") else None,
                    )
                )
    return items


def _build_adapter(args: argparse.Namespace) -> JudgeAdapter:
    _enforce_v032_full_escalation(args)
    tier1_adapter: LocalOnnxAdapter | WindowedOnnxAdapter | None = None
    if args.onnx_model:
        from medjudge.tier1.calibration import CalibrationManifest  # noqa: PLC0415
        from medjudge.tier1.runtime import Tier1ONNXClassifier  # noqa: PLC0415

        manifest = CalibrationManifest(temperature=args.temperature)
        clf = Tier1ONNXClassifier(
            onnx_model_path=args.onnx_model,
            tokenizer=args.tokenizer or Path(args.onnx_model).parent / "tokenizer.json",
            calibration_manifest=manifest,
        )
        # v0.3.2 primary LTT rule is 0% certified local coverage: never accept locally.
        if args.windowed:
            tier1_adapter = WindowedOnnxAdapter(clf, tau_pass=None, tau_fail=None)
        else:
            tier1_adapter = LocalOnnxAdapter(clf, tau_pass=None, tau_fail=None)

    tier2_adapter = _build_tier2_adapter(args)
    if tier1_adapter is not None:
        return CascadeAdapter(tier1_adapter, tier2=tier2_adapter)
    if tier2_adapter is not None:
        return tier2_adapter
    raise RuntimeError(
        "Configure --onnx-model (with optional --dry-run) or --provider deepseek|openai."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medjudge-audit",
        description="MedJudge-S1 v0.3 modular clinical evaluation & stress-test CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("canary", "counterfactuals", "adversarial", "shortcuts", "calibration", "all"):
        sp = sub.add_parser(cmd, help=f"Run the {cmd} audit suite.")
        sp.add_argument("--provider", choices=("none", "deepseek", "openai"), default="none")
        sp.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
        sp.add_argument("--base-url", default="https://api.openai.com/v1")
        sp.add_argument("--model", default="deepseek-flash")
        sp.add_argument("--no-thinking", action="store_true")
        sp.add_argument("--reasoning-effort", choices=("low", "high", "max"), default="high")
        sp.add_argument("--onnx-model", type=Path, default=None)
        sp.add_argument("--tokenizer", type=Path, default=None)
        sp.add_argument("--windowed", action="store_true")
        sp.add_argument("--counterfactuals-file", type=Path, default=None)
        sp.add_argument("--temperature", type=float, default=V032_SCALAR_T)
        sp.add_argument(
            "--tau-pass",
            type=float,
            default=None,
            help="Disabled under v0.3.2 (0%% certified local coverage; ignored).",
        )
        sp.add_argument(
            "--tau-fail",
            type=float,
            default=None,
            help="Disabled under v0.3.2 (0%% certified local coverage; ignored).",
        )
        sp.add_argument("--dry-run", action="store_true", help="Run Tier 1 without Tier 2 calls.")
        sp.add_argument("--input", type=Path, default=None, help="Input AuditItem JSONL file.")
        sp.add_argument("--cache-dir", type=Path, default=None)
        sp.add_argument("--output", type=Path, default=None)
        sp.add_argument("--skip-canary", action="store_true")
        sp.add_argument("--non-strict-canary", action="store_true")
        sp.add_argument("--split-by-source-tag", action="store_true")
        sp.add_argument(
            "--policy",
            choices=ALLOWED_CLI_POLICIES,
            default="v0.3.2",
        )
        sp.add_argument("--stratum", choices=("ei", "ragtruth", "auto"), default="auto")
        sp.add_argument("--policy-bundle", type=Path, default=None)
    ev = sub.add_parser(
        "evaluate",
        help="Evaluate a single item under v0.3.2 (v0.4.0..v1.0.0-rc1 blocked as invalid, pending rerun).",
    )
    ev.add_argument(
        "--policy",
        choices=ALLOWED_CLI_POLICIES,
        default="v0.3.2",
    )
    ev.add_argument("--stratum", choices=("ei", "ragtruth", "auto"), default="auto")
    ev.add_argument("--policy-bundle", type=Path, default=None)
    ev.add_argument("--reference", required=True)
    ev.add_argument("--candidate", required=True)
    ev.add_argument("--provider", choices=("none", "deepseek", "openai"), default="none")
    ev.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    ev.add_argument("--base-url", default="https://api.openai.com/v1")
    ev.add_argument("--model", default="deepseek-flash")
    ev.add_argument("--no-thinking", action="store_true")
    ev.add_argument("--reasoning-effort", choices=("low", "high", "max"), default="high")
    ev.add_argument("--dry-run", action="store_true", help="Do not call Tier 2; emit UNKNOWN/ESCALATE.")
    ev.add_argument("--onnx-model", type=Path, default=None)
    ev.add_argument("--tokenizer", type=Path, default=None)
    ev.add_argument("--temperature", type=float, default=V032_SCALAR_T)
    ev.add_argument(
        "--tau-pass",
        type=float,
        default=None,
        help="Disabled under v0.3.2 (0%% certified local coverage; ignored).",
    )
    ev.add_argument(
        "--tau-fail",
        type=float,
        default=None,
        help="Disabled under v0.3.2 (0%% certified local coverage; ignored).",
    )
    ev.add_argument("--query-date", default=None)
    ev.add_argument("--always-audit-omissions", action="store_true")
    gc = sub.add_parser("governance-check", help="Validate locked PolicyBundle SHA-256 provenance.")
    gc.add_argument(
        "--policy-bundle",
        type=Path,
        default=Path("artifacts/v1_0_prereg/v1_0_policy_bundle.json"),
    )
    return parser


def _sha256_file(path: Path) -> str:
    import hashlib  # noqa: PLC0415

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "governance-check":
        bpath = Path(args.policy_bundle)
        if not bpath.exists():
            print(json.dumps({"status": "MISSING", "bundle": str(bpath)}, indent=2))
            return 1
        bundle = json.loads(bpath.read_text(encoding="utf-8"))
        locked_hashes = bundle.get("module_sha256", {})
        mismatches: dict[str, dict[str, str]] = {}
        for rel_p, exp_h in locked_hashes.items():
            fp = Path(rel_p)
            act_h = _sha256_file(fp) if fp.exists() else "MISSING"
            if act_h != exp_h:
                mismatches[rel_p] = {"expected": str(exp_h), "actual": act_h}
        out = {
            "status": "OK" if not mismatches else "HASH_MISMATCH",
            "policy_version": bundle.get("policy_version"),
            "parent_osf_doi": bundle.get("parent_osf_doi"),
            "calibration_epoch": bundle.get("calibration_epoch"),
            "entity_overlap_forward_vs_omission": bundle.get("entity_overlap_forward_vs_omission"),
            "n_modules_verified": len(locked_hashes) - len(mismatches),
            "n_modules_total": len(locked_hashes),
            "mismatches": mismatches,
            "governance_config": bundle.get("governance_config"),
        }
        print(json.dumps(out, indent=2))
        return 0 if not mismatches else 1
    if getattr(args, "policy", None) in INVALID_PENDING_RERUN_POLICIES:
        print(
            f"Error: policy '{args.policy}' is invalid, pending rerun "
            "(see docs/INVALID_RESULTS.md). Only '--policy v0.3.2' is currently enabled.",
            file=sys.stderr,
        )
        return 2
    if args.command == "evaluate":
        _enforce_v032_full_escalation(args)
        tier1_diag: dict[str, Any] | None = None
        if args.onnx_model:
            from medjudge.tier1.calibration import (  # noqa: PLC0415
                CalibrationManifest,
                apply_temperature,
            )
            from medjudge.tier1.runtime import Tier1ONNXClassifier  # noqa: PLC0415

            clf = Tier1ONNXClassifier(
                onnx_model_path=args.onnx_model,
                tokenizer=args.tokenizer or Path(args.onnx_model).parent / "tokenizer.json",
                calibration_manifest=CalibrationManifest(temperature=args.temperature),
            )
            logits = clf.predict_logits(args.reference, args.candidate)
            probs = apply_temperature(logits, args.temperature)
            tier1_diag = {
                "p_pass": float(probs[0]),
                "p_fail": float(probs[1]),
                "p_unknown": float(probs[2]),
                "temperature": float(args.temperature),
            }

        tier2_adapter = _build_tier2_adapter(args)
        if tier2_adapter is not None:
            item = AuditItem(
                item_id="cli_eval_0",
                reference_context=args.reference,
                candidate_response=args.candidate,
            )
            t2_pred = tier2_adapter.predict_batch([item])[0]
            out_eval: dict[str, Any] = {
                "policy_version": "v0.3.2",
                "verdict": t2_pred.verdict.value,
                "routed_verdict": t2_pred.verdict.value,
                "tier_used": "tier2",
                "escalated": True,
                "accepted_local": False,
                "escalation_reason": V032_ESCALATION_REASON,
                "served_model": t2_pred.served_model,
            }
        elif args.dry_run or tier1_diag is not None:
            # v0.3.2 never auto-accepts locally; without Tier 2, always abstain/escalate.
            out_eval = {
                "policy_version": "v0.3.2",
                "verdict": Verdict.UNKNOWN.value,
                "routed_verdict": "ESCALATE",
                "tier_used": "escalated_no_tier2",
                "escalated": True,
                "accepted_local": False,
                "escalation_reason": V032_ESCALATION_REASON,
                "served_model": None,
            }
        else:
            print(
                "Error: configure '--provider deepseek|openai', '--onnx-model', or '--dry-run'.",
                file=sys.stderr,
            )
            return 2
        if tier1_diag is not None:
            out_eval["tier1_diagnostic"] = tier1_diag
        print(json.dumps(out_eval, indent=2))
        return 0
    adapter = _build_adapter(args)
    items = _load_items_jsonl(args.input) if args.input else []
    cf_cases = (
        load_counterfactual_cases_jsonl(args.counterfactuals_file)
        if args.counterfactuals_file
        else None
    )
    runner = AuditSuiteRunner(
        adapter,
        cache_dir=args.cache_dir,
        run_canary_preflight=not args.skip_canary,
        canary_strict=not args.non_strict_canary,
    )
    report: dict[str, Any] = runner.run(
        [args.command],
        items=items,
        counterfactual_cases=cf_cases,
        output_path=args.output,
        split_by_source_tag=args.split_by_source_tag,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
