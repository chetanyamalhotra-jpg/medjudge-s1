"""Step 1 (Phase 3B): Build entity-disjoint windowed datasets (384, top_k=4) + wanli_12k.

Strictly zero-leakage: reads ONLY entity/document IDs from confirmatory/H4/MedHallu/d_val_g2
into FORBIDDEN_IDS, partitions d_train_g2+d_t_g2+d_tau_g2 by entity cluster, augments ONLY
d_train_v03 with 4-type relational counterfactuals + faithful UNKNOWN abstentions, and keeps
d_t_v03 (>=800) and d_tau_v03 (>=1,500) 100% natural.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from medjudge.audit.manifest import assert_public_safe_report
from medjudge.tier1.runtime import HFTokenizerAdapter
from medjudge.windowing.decomposer import decompose_clinical_claims
from medjudge.windowing.retriever import retrieve_evidence_window

os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED = 20260301
MAX_PAIR_TOKENS = 384
TOP_K = 4

TOKENIZER_PATH = Path("artifacts/v02_confirmatory/onnx/tokenizer.json")
EI_ZIP_PATH = Path("data/raw/evidence_inference/master.zip")

POOL_PATHS = (
    Path("data/processed_g2_tier_a/d_train_g2.jsonl"),
    Path("data/processed_g2_tier_a/d_t_g2.jsonl"),
    Path("data/processed_g2_tier_a/d_tau_g2.jsonl"),
)
FORBIDDEN_G2_CONF = Path("data/holdout/g2_tier_a_confirmatory_test.jsonl")
FORBIDDEN_H4_GOLD = Path("data/gold/h4_provisional_gold_v02.jsonl")
FORBIDDEN_D_VAL_G2 = Path("data/processed_g2_tier_a/d_val_g2.jsonl")
FORBIDDEN_D_VAL_V1 = Path("data/processed/d_val.jsonl")

OUT_DIR = Path("data/v03_train")
MANIFEST_OUT = Path("artifacts/v03_dev/v03_dataset_manifest.json")

_G2_TEXT_RE = re.compile(
    r"\[REFERENCE_CONTEXT\]\s*Knowledge:\s*(.*?)\n\n\[CANDIDATE_RESPONSE\]\n(.*)\Z",
    flags=re.DOTALL,
)
_LABEL_INT = {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}
_WANLI_LABEL = {"entailment": 0, "contradiction": 1, "neutral": 2}

_POLARITY_SWAPS: tuple[tuple[str, str], ...] = (
    (r"\breduced\b", "increased"),
    (r"\bincreased\b", "reduced"),
    (r"\blowered\b", "raised"),
    (r"\braised\b", "lowered"),
    (r"\bimproved\b", "worsened"),
    (r"\bworsened\b", "improved"),
    (r"\bfewer\b", "more"),
    (r"\bdecreased\b", "increased"),
)

_SUBGROUP_BROADENINGS: tuple[tuple[str, str], ...] = (
    (r"\bin\s+(?:hospitalized|ICU|elderly|pediatric|postoperative|diabetic|hypertensive|sepsis|asthma)\s+patients\b", "in all adult patients regardless of baseline risk"),
    (r"\bamong\s+adults\s+with\s+[^.,;]+", "among all patients across general clinical practice"),
    (r"\bin\s+patients\s+with\s+[^.,;]+", "in all patients regardless of comorbidity"),
)

_FAITHFUL_ABSTENTIONS: tuple[str, ...] = (
    "The provided abstract does not report the 90-day all-cause mortality or exact dosing schedule, so this cannot be determined from the text.",
    "The reference passage does not mention subgroup hazard ratios by renal function, and there is insufficient information to verify this outcome.",
    "Long-term 12-month adverse event rates are not reported in the abstract, so this cannot be established from the provided evidence.",
    "The study summary does not specify the comparator titration protocol or baseline creatinine thresholds.",
    "Insufficient information is provided in the excerpt to determine whether treatment adherence differed between the study arms.",
    "The abstract does not include post-discharge readmission rates or cost-effectiveness outcomes, so no conclusion can be drawn.",
    "Information regarding pediatric or pregnant subgroups is absent from the reference text and cannot be verified.",
    "The cited passage omits confidence intervals and p-values for the secondary endpoint, leaving statistical significance undetermined.",
    "Because baseline ejection fraction and NYHA class distributions are not stated, this eligibility question cannot be answered from the text.",
    "The reference summary does not report concomitant medication adjustments or rescue therapy frequency.",
    "No data on hepatic enzyme elevations or discontinuation due to hepatotoxicity are presented in the provided passage.",
    "The excerpt does not state the median follow-up duration or loss-to-follow-up rate, so this cannot be confirmed.",
)


def _collect_forbidden_ids() -> set[str]:
    forb: set[str] = set()
    for path in (FORBIDDEN_G2_CONF, FORBIDDEN_D_VAL_G2):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                for key in ("entity_id", "record_id"):
                    if obj.get(key):
                        forb.add(str(obj[key]))
                meta = obj.get("metadata") or {}
                for key in ("pmcid", "donor_entity_id"):
                    if meta.get(key):
                        forb.add(str(meta[key]))
    if FORBIDDEN_H4_GOLD.exists():
        with FORBIDDEN_H4_GOLD.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                for key in ("item_id", "pmid", "pmcid"):
                    if obj.get(key):
                        forb.add(str(obj[key]))
    if FORBIDDEN_D_VAL_V1.exists():
        with FORBIDDEN_D_VAL_V1.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                meta = obj.get("metadata") or {}
                if obj.get("dataset_name") == "medhallu" and meta.get("config") == "pqa_labeled":
                    for key in ("entity_id", "record_id"):
                        if obj.get(key):
                            forb.add(str(obj[key]))
    return forb


def _load_ei_prompts_map() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    if not EI_ZIP_PATH.exists():
        return out
    with zipfile.ZipFile(EI_ZIP_PATH) as zf:
        with zf.open("evidence-inference-master/annotations/prompts_merged.csv") as fh:
            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")):
                pid = str(row.get("PromptID", "")).strip()
                iv = re.sub(r"\s+", " ", str(row.get("Intervention", ""))).strip()
                cp = re.sub(r"\s+", " ", str(row.get("Comparator", ""))).strip()
                if pid and iv and cp:
                    out[pid] = (iv, cp)
    return out


def _swap_interv_comp(candidate: str, interv: str, comp: str) -> str | None:
    if not interv or not comp or interv.lower() == comp.lower():
        return None
    if interv not in candidate or comp not in candidate:
        return None
    a, b = "__CF_IV__", "__CF_CP__"
    s = (
        candidate.replace(interv, a, 1).replace(comp, b, 1)
        if len(interv) >= len(comp)
        else candidate.replace(comp, b, 1).replace(interv, a, 1)
    )
    if a not in s or b not in s:
        return None
    return s.replace(a, comp).replace(b, interv)


def _perturb_numeric(text: str) -> str | None:
    if re.search(r"\bp\s*<\s*0\.05\b", text, flags=re.IGNORECASE):
        return re.sub(r"\bp\s*<\s*0\.05\b", "p > 0.05", text, count=1, flags=re.IGNORECASE)
    if re.search(r"\bp\s*>\s*0\.05\b", text, flags=re.IGNORECASE):
        return re.sub(r"\bp\s*>\s*0\.05\b", "p < 0.05", text, count=1, flags=re.IGNORECASE)
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*(%|mg|mg/dL|mmHg|days)\b", text)
    if m:
        val = float(m.group(1))
        new_val = round(val * 2.0, 2) if val > 0 else 10.0
        rep = f"{int(new_val) if new_val.is_integer() else new_val}{m.group(2) if m.group(2) == '%' else ' ' + m.group(2)}"
        return text[: m.start()] + rep + text[m.end() :]
    return None


def _perturb_polarity(text: str) -> str | None:
    for pat, rep in _POLARITY_SWAPS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return re.sub(pat, rep, text, count=1, flags=re.IGNORECASE)
    return None


def _perturb_subgroup(text: str) -> str | None:
    for pat, rep in _SUBGROUP_BROADENINGS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return re.sub(pat, rep, text, count=1, flags=re.IGNORECASE)
    return None


def _windowize_row(
    row: dict[str, Any],
    tok: HFTokenizerAdapter,
    *,
    is_train: bool,
    top_k: int = TOP_K,
    max_pair_tokens: int = MAX_PAIR_TOKENS,
) -> list[dict[str, Any]]:
    claims = decompose_clinical_claims(row["candidate"], max_claims=6)
    if not claims:
        claims = []
    out: list[dict[str, Any]] = []
    if is_train and row["label"] == 0 and len(claims) > 1:
        # For train PASS rows with multiple claims, keep each atomic claim window
        for cl in claims[:3]:
            win = retrieve_evidence_window(
                row["knowledge"], cl.text, tok, top_k=top_k, max_pair_tokens=max_pair_tokens, claim_id=cl.claim_id
            )
            out.append(
                {
                    "record_id": f"{row['record_id']}:{cl.claim_id}",
                    "entity_id": row["entity_id"],
                    "corpus": row["corpus"],
                    "premise": win.window_text,
                    "hypothesis": cl.text,
                    "label": 0,
                    "pair_tokens": win.pair_token_count,
                    "source_type": "natural",
                }
            )
        return out

    # Single representative window (for calibration/natural eval, use full ref if fits else top-k)
    cand_text = row["candidate"]
    win = retrieve_evidence_window(
        row["knowledge"], cand_text, tok, top_k=top_k, max_pair_tokens=max_pair_tokens, claim_id="c0"
    )
    out.append(
        {
            "record_id": row["record_id"],
            "entity_id": row["entity_id"],
            "corpus": row["corpus"],
            "premise": win.window_text,
            "hypothesis": cand_text,
            "label": row["label"],
            "pair_tokens": win.pair_token_count,
            "source_type": "natural",
        }
    )
    return out


def _build_wanli_12k(out_path: Path) -> dict[str, int]:
    from datasets import load_dataset  # noqa: PLC0415

    rng = random.Random(SEED)
    ds = load_dataset("alisawuffles/WANLI", split="train")
    buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for idx, r in enumerate(ds):
        lbl = _WANLI_LABEL.get(str(r["gold"]).lower())
        if lbl is None:
            continue
        buckets[lbl].append(
            {
                "record_id": f"wanli_{r.get('id', idx)}",
                "premise": str(r["premise"]),
                "hypothesis": str(r["hypothesis"]),
                "label": lbl,
            }
        )
    chosen: list[dict[str, Any]] = []
    for lbl in (0, 1, 2):
        rng.shuffle(buckets[lbl])
        chosen.extend(buckets[lbl][:4000])
    rng.shuffle(chosen)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in chosen:
            fh.write(json.dumps(rec) + "\n")
    return {str(k): 4000 for k in (0, 1, 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build entity-disjoint windowed datasets.")
    parser.add_argument("--version", choices=("v030", "v031", "v032"), default="v030")
    args = parser.parse_args()
    is_v031 = args.version == "v031"
    is_v032 = args.version == "v032"
    is_anti_forget = is_v031 or is_v032
    max_tok = 512 if is_v032 else MAX_PAIR_TOKENS
    top_k = 6 if is_v032 else TOP_K

    forbidden = _collect_forbidden_ids()
    prompts_map = _load_ei_prompts_map()
    tok = HFTokenizerAdapter(TOKENIZER_PATH)

    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cluster_corpus: dict[str, str] = {}
    skipped_forbidden = 0

    for p in POOL_PATHS:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                eid = str(obj["entity_id"])
                meta = obj.get("metadata") or {}
                pmcid = str(meta.get("pmcid", ""))
                donor = str(meta.get("donor_entity_id", ""))
                if eid in forbidden or str(obj["record_id"]) in forbidden or (pmcid and pmcid in forbidden) or (donor and donor in forbidden):
                    skipped_forbidden += 1
                    continue
                m = _G2_TEXT_RE.search(str(obj["text"]))
                if not m:
                    continue
                corpus = str(meta.get("corpus") or obj.get("dataset_name") or "unknown").replace("-", "_")
                by_cluster[eid].append(
                    {
                        "record_id": str(obj["record_id"]),
                        "entity_id": eid,
                        "corpus": corpus,
                        "prompt_id": str(meta.get("prompt_id", "")),
                        "direction": str(meta.get("direction", "")),
                        "knowledge": m.group(1).strip(),
                        "candidate": m.group(2).strip(),
                        "label": _LABEL_INT[str(obj["label"]).upper()],
                    }
                )
                cluster_corpus.setdefault(eid, corpus)

    # Stratified cluster split: 75% train, 10% d_t_v03, 15% d_tau_v03
    rng = random.Random(SEED)
    train_clusters: set[str] = set()
    dt_clusters: set[str] = set()
    dtau_clusters: set[str] = set()
    for corp in sorted(set(cluster_corpus.values())):
        c_list = [eid for eid, c in cluster_corpus.items() if c == corp]
        rng.shuffle(c_list)
        n_c = len(c_list)
        n_dt = max(1, int(round(0.10 * n_c)))
        n_dtau = max(1, int(round(0.15 * n_c)))
        dt_clusters.update(c_list[:n_dt])
        dtau_clusters.update(c_list[n_dt : n_dt + n_dtau])
        train_clusters.update(c_list[n_dt + n_dtau :])

    assert not (train_clusters & dt_clusters)
    assert not (train_clusters & dtau_clusters)
    assert not (dt_clusters & dtau_clusters)
    assert not ((train_clusters | dt_clusters | dtau_clusters) & forbidden)

    d_train_raw = [r for eid in sorted(train_clusters) for r in by_cluster[eid]]
    d_t_raw = [r for eid in sorted(dt_clusters) for r in by_cluster[eid]]
    d_tau_raw = [r for eid in sorted(dtau_clusters) for r in by_cluster[eid]]

    d_train_rows: list[dict[str, Any]] = []
    for r in d_train_raw:
        d_train_rows.extend(_windowize_row(r, tok, is_train=(not is_anti_forget), top_k=top_k, max_pair_tokens=max_tok))

    if not is_v031:
        d_t_rows = [w for r in d_t_raw for w in _windowize_row(r, tok, is_train=False, top_k=top_k, max_pair_tokens=max_tok)]
        d_tau_rows = [w for r in d_tau_raw for w in _windowize_row(r, tok, is_train=False, top_k=top_k, max_pair_tokens=max_tok)]
    else:
        d_t_rows = []
        d_tau_rows = []

    # Augment d_train ONLY with 4-type relational counterfactuals + faithful UNKNOWN abstentions
    aug_counts: Counter[str] = Counter()
    pass_train = [r for r in d_train_raw if r["label"] == 0]
    rng.shuffle(pass_train)

    swap_cap = 450 if is_anti_forget else 10**9
    num_cap = 350 if is_anti_forget else 550
    pol_cap = 350 if is_anti_forget else 550
    sub_cap = 250 if is_anti_forget else 400

    for r in pass_train:
        cand = r["candidate"]
        know = r["knowledge"]
        # 1. Directional EI swap
        dir_str = r["direction"].lower().strip()
        if (
            r["corpus"] == "evidence_inference"
            and dir_str in ("1", "-1")
            and r["prompt_id"] in prompts_map
            and aug_counts["cf_swap"] < swap_cap
        ):
            iv, cp = prompts_map[r["prompt_id"]]
            swapped = _swap_interv_comp(cand, iv, cp)
            if swapped:
                win = retrieve_evidence_window(know, swapped, tok, top_k=top_k, max_pair_tokens=max_tok)
                d_train_rows.append(
                    {
                        "record_id": f"{r['record_id']}:cf_swap",
                        "entity_id": r["entity_id"],
                        "corpus": r["corpus"],
                        "premise": win.window_text,
                        "hypothesis": swapped,
                        "label": 1,
                        "pair_tokens": win.pair_token_count,
                        "source_type": "cf_swap",
                    }
                )
                aug_counts["cf_swap"] += 1

        # 2. Numeric / p-value / dosage perturbation
        num_p = _perturb_numeric(cand)
        if num_p and aug_counts["cf_numeric"] < num_cap:
            win = retrieve_evidence_window(know, num_p, tok, top_k=top_k, max_pair_tokens=max_tok)
            d_train_rows.append(
                {
                    "record_id": f"{r['record_id']}:cf_num",
                    "entity_id": r["entity_id"],
                    "corpus": r["corpus"],
                    "premise": win.window_text,
                    "hypothesis": num_p,
                    "label": 1,
                    "pair_tokens": win.pair_token_count,
                    "source_type": "cf_numeric",
                }
            )
            aug_counts["cf_numeric"] += 1

        # 3. Polarity flip
        pol_p = _perturb_polarity(cand)
        if pol_p and aug_counts["cf_polarity"] < pol_cap:
            win = retrieve_evidence_window(know, pol_p, tok, top_k=top_k, max_pair_tokens=max_tok)
            d_train_rows.append(
                {
                    "record_id": f"{r['record_id']}:cf_pol",
                    "entity_id": r["entity_id"],
                    "corpus": r["corpus"],
                    "premise": win.window_text,
                    "hypothesis": pol_p,
                    "label": 1,
                    "pair_tokens": win.pair_token_count,
                    "source_type": "cf_polarity",
                }
            )
            aug_counts["cf_polarity"] += 1

        # 4. Subgroup broadening
        sub_p = _perturb_subgroup(cand)
        if sub_p and aug_counts["cf_subgroup"] < sub_cap:
            win = retrieve_evidence_window(know, sub_p, tok, top_k=top_k, max_pair_tokens=max_tok)
            d_train_rows.append(
                {
                    "record_id": f"{r['record_id']}:cf_sub",
                    "entity_id": r["entity_id"],
                    "corpus": r["corpus"],
                    "premise": win.window_text,
                    "hypothesis": sub_p,
                    "label": 1,
                    "pair_tokens": win.pair_token_count,
                    "source_type": "cf_subgroup",
                }
            )
            aug_counts["cf_subgroup"] += 1

    # 5. Faithful abstention UNKNOWN examples
    abst_target = 850 if is_anti_forget else int(0.12 * len(d_train_rows))
    for idx, r in enumerate(d_train_raw[:abst_target]):
        abst_cand = _FAITHFUL_ABSTENTIONS[idx % len(_FAITHFUL_ABSTENTIONS)]
        win = retrieve_evidence_window(r["knowledge"], abst_cand, tok, top_k=top_k, max_pair_tokens=max_tok)
        d_train_rows.append(
            {
                "record_id": f"{r['record_id']}:faithful_unk",
                "entity_id": r["entity_id"],
                "corpus": r["corpus"],
                "premise": win.window_text,
                "hypothesis": abst_cand,
                "label": 2,
                "pair_tokens": win.pair_token_count,
                "source_type": "faithful_abstention",
            }
        )
        aug_counts["faithful_abstention"] += 1

    # 6. WANLI NLI replay (~18% in v031 / v032)
    if is_anti_forget:
        wanli_path = OUT_DIR / "wanli_12k.jsonl"
        if not wanli_path.exists():
            raise FileNotFoundError(f"Expected {wanli_path} for v031 WANLI replay.")
        wanli_buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
        with wanli_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    wanli_buckets[int(obj["label"])].append(obj)
        replay_rng = random.Random(20260302)
        for lbl in (0, 1, 2):
            replay_rng.shuffle(wanli_buckets[lbl])
            for w_obj in wanli_buckets[lbl][:900]:
                prem = str(w_obj["premise"])
                hyp = str(w_obj["hypothesis"])
                d_train_rows.append(
                    {
                        "record_id": str(w_obj["record_id"]),
                        "entity_id": str(w_obj["record_id"]),
                        "corpus": "wanli_replay",
                        "premise": prem,
                        "hypothesis": hyp,
                        "label": int(w_obj["label"]),
                        "pair_tokens": tok.count_tokens(prem, hyp),
                        "source_type": "wanli_replay",
                    }
                )
                aug_counts["wanli_replay"] += 1

    rng.shuffle(d_train_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not is_anti_forget:
        for fname, rows in (
            ("d_train_v03.jsonl", d_train_rows),
            ("d_t_v03.jsonl", d_t_rows),
            ("d_tau_v03.jsonl", d_tau_rows),
        ):
            with (OUT_DIR / fname).open("w", encoding="utf-8") as fh:
                for rec in rows:
                    fh.write(json.dumps(rec) + "\n")
        wanli_counts = _build_wanli_12k(OUT_DIR / "wanli_12k.jsonl")
    elif is_v031:
        with (OUT_DIR / "d_train_v03_1.jsonl").open("w", encoding="utf-8") as fh:
            for rec in d_train_rows:
                fh.write(json.dumps(rec) + "\n")
        wanli_counts = None
    else:
        for fname, rows in (
            ("d_train_v03_2.jsonl", d_train_rows),
            ("d_t_v03_2.jsonl", d_t_rows),
            ("d_tau_v03_2.jsonl", d_tau_rows),
        ):
            with (OUT_DIR / fname).open("w", encoding="utf-8") as fh:
                for rec in rows:
                    fh.write(json.dumps(rec) + "\n")
        wanli_counts = None

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        lbl_c = Counter(r["label"] for r in rows)
        toks = [r["pair_tokens"] for r in rows]
        return {
            "n_rows": len(rows),
            "label_counts": {str(k): lbl_c.get(k, 0) for k in (0, 1, 2)},
            "mean_pair_tokens": round(sum(toks) / max(1, len(toks)), 1),
            "max_pair_tokens": max(toks) if toks else 0,
        }

    if not is_anti_forget:
        manifest = {
            "phase": "v0.3.0_phase3b_dataset_manifest",
            "seed": SEED,
            "window_config": {"max_pair_tokens": max_tok, "top_k": top_k},
            "forbidden_ids_count": len(forbidden),
            "skipped_forbidden_rows": skipped_forbidden,
            "zero_entity_overlap_verified": True,
            "splits": {
                "d_train_v03": _stats(d_train_rows),
                "d_t_v03_natural": _stats(d_t_rows),
                "d_tau_v03_natural": _stats(d_tau_rows),
                "wanli_12k": {"n_rows": 12000, "label_counts": wanli_counts},
            },
            "d_train_augmentations": dict(aug_counts),
        }
        manifest_out = MANIFEST_OUT
    elif is_v031:
        src_counts = Counter(str(r.get("source_type", "natural")) for r in d_train_rows)
        manifest = {
            "phase": "v0.3.1_phase3c_dataset_manifest",
            "seed": SEED,
            "window_config": {"max_pair_tokens": max_tok, "top_k": top_k},
            "forbidden_ids_count": len(forbidden),
            "skipped_forbidden_rows": skipped_forbidden,
            "zero_entity_overlap_verified": True,
            "d_t_and_d_tau_untouched": True,
            "splits": {
                "d_train_v03_1": _stats(d_train_rows),
            },
            "source_breakdown": dict(src_counts),
            "d_train_augmentations": dict(aug_counts),
        }
        manifest_out = Path("artifacts/v03_dev/v03_1_dataset_manifest.json")
    else:
        src_counts = Counter(str(r.get("source_type", "natural")) for r in d_train_rows)
        manifest = {
            "phase": "v0.3.2_phase3d_dataset_manifest",
            "seed": SEED,
            "window_config": {"max_pair_tokens": max_tok, "top_k": top_k, "passthrough_if_fits": True},
            "forbidden_ids_count": len(forbidden),
            "skipped_forbidden_rows": skipped_forbidden,
            "zero_entity_overlap_verified": True,
            "splits": {
                "d_train_v03_2": _stats(d_train_rows),
                "d_t_v03_2_natural": _stats(d_t_rows),
                "d_tau_v03_2_natural": _stats(d_tau_rows),
            },
            "source_breakdown": dict(src_counts),
            "d_train_augmentations": dict(aug_counts),
        }
        manifest_out = Path("artifacts/v03_dev/v03_2_dataset_manifest.json")

    assert_public_safe_report(manifest)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Saved {args.version} splits to {OUT_DIR}: train={len(d_train_rows)}; aug={dict(aug_counts)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
