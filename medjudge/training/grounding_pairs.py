"""Deterministic, zero-API-cost symmetric evidence-swapping grounding pair generator."""

from __future__ import annotations

import ast
import random
import re
from typing import Any

from pydantic import BaseModel

from medjudge.schemas.models import Verdict
from medjudge.training.license_quarantine import DatasetRecord, FourWaySplits

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "to",
        "and",
        "or",
        "for",
        "with",
        "on",
        "at",
        "by",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "that",
        "this",
        "these",
        "those",
        "as",
        "it",
        "its",
        "than",
        "we",
        "our",
        "study",
        "patients",
        "patient",
        "group",
        "groups",
        "results",
        "conclusion",
        "conclusions",
        "may",
        "can",
        "not",
        "no",
        "yes",
    }
)

# Balanced bidirectional antonym/significance swap table: applied across the entire
# Knowledge abstract so FAIL abstracts are internally self-consistent contradictions.
SYMMETRIC_FLIP_PAIRS: tuple[tuple[str, str], ...] = (
    (r"\bincreased\b", "decreased"),
    (r"\bdecreased\b", "increased"),
    (r"\bincrease\b", "decrease"),
    (r"\bdecrease\b", "increase"),
    (r"\bincreasing\b", "decreasing"),
    (r"\bdecreasing\b", "increasing"),
    (r"\bhigher\b", "lower"),
    (r"\blower\b", "higher"),
    (r"\bimproved\b", "worsened"),
    (r"\bworsened\b", "improved"),
    (r"\bimprovement\b", "deterioration"),
    (r"\bdeterioration\b", "improvement"),
    (r"\bpositive\b", "negative"),
    (r"\bnegative\b", "positive"),
    (r"\bgreater\b", "smaller"),
    (r"\bsmaller\b", "greater"),
    (r"\bbetter\b", "worse"),
    (r"\bworse\b", "better"),
    (r"\blonger\b", "shorter"),
    (r"\bshorter\b", "longer"),
    (r"\bpresent\b", "absent"),
    (r"\babsent\b", "present"),
    (r"\bp\s*<\s*0\.05\b", "p > 0.05"),
    (r"\bp\s*>\s*0\.05\b", "p < 0.05"),
    (r"\bp\s*<\s*0\.01\b", "p > 0.01"),
    (r"\bp\s*>\s*0\.01\b", "p < 0.01"),
)

_FLIP_FAMILY_REGEXES: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = tuple(
    (
        re.compile(SYMMETRIC_FLIP_PAIRS[2 * k][0], flags=re.IGNORECASE),
        re.compile(SYMMETRIC_FLIP_PAIRS[2 * k + 1][0], flags=re.IGNORECASE),
    )
    for k in range(len(SYMMETRIC_FLIP_PAIRS) // 2)
)

# Benign bidirectional clinical synonym swaps applied symmetrically to PASS (and FAIL)
# abstracts as label-preserving control edits so edit-detection shortcuts cannot separate PASS vs FAIL.
CONTROL_SYNONYM_PAIRS: tuple[tuple[str, str], ...] = (
    (r"\bstudy\b", "investigation"),
    (r"\binvestigation\b", "study"),
    (r"\bpatients\b", "participants"),
    (r"\bparticipants\b", "patients"),
    (r"\bevaluated\b", "assessed"),
    (r"\bassessed\b", "evaluated"),
    (r"\bobserved\b", "noted"),
    (r"\bnoted\b", "observed"),
    (r"\bdemonstrated\b", "showed"),
    (r"\bshowed\b", "demonstrated"),
    (r"\btreatment\b", "therapy"),
    (r"\btherapy\b", "treatment"),
    (r"\banalysis\b", "evaluation"),
    (r"\bevaluation\b", "analysis"),
    (r"\bconducted\b", "performed"),
    (r"\bperformed\b", "conducted"),
    (r"\bassociated\b", "linked"),
    (r"\blinked\b", "associated"),
)

_CANONICAL_GROUNDING_PROMPT = (
    "Are all clinical facts and numerical figures in the candidate response "
    "faithfully grounded in the provided reference context without unsupported fabrication?"
)


class RawMedHalluItem(BaseModel):
    """Canonical unsplit MedHallu source item keyed by entity_id."""

    entity_id: str
    config: str
    question: str
    knowledge: str
    ground_truth: str
    difficulty: str = ""
    category: str = ""


def format_knowledge(raw: Any) -> str:
    """Normalize MedHallu Knowledge list or serialized list string into plain prose."""
    if isinstance(raw, list):
        return " ".join(str(x).strip() for x in raw if str(x).strip())
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return " ".join(str(x).strip() for x in parsed if str(x).strip())
            except (ValueError, SyntaxError):
                pass
        return s
    return str(raw).strip()


def format_grounding_text(question: str, knowledge: str, candidate: str) -> str:
    """Format a canonical s2_medhallu_grounding cross-encoder record."""
    return (
        "[RUBRIC_CRITERION]\n"
        "ID: s2_medhallu_grounding\n"
        f"Prompt: {_CANONICAL_GROUNDING_PROMPT}\n\n"
        f"[REFERENCE_CONTEXT]\nQuestion: {question.strip()}\nKnowledge: {knowledge.strip()}\n\n"
        f"[CANDIDATE_RESPONSE]\n{candidate.strip()}"
    )


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


def _position_bucket(idx: int, total: int) -> str:
    if idx == 0:
        return "head"
    if idx == total - 1:
        return "tail"
    return "mid"


def _match_case(source: str, target: str) -> str:
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def _apply_bidirectional_table(
    text: str,
    table: tuple[tuple[str, str], ...],
    token_prefix: str,
) -> tuple[str, list[tuple[int, str]]]:
    """Simultaneously swap paired patterns using placeholders; return (new_text, matched_entries)."""
    out = text
    replacements: dict[str, str] = {}
    matched: list[tuple[int, str]] = []
    counter = 0

    for pair_idx, (pattern, rep) in enumerate(table):
        compiled = re.compile(pattern, flags=re.IGNORECASE)

        def _repl_fn(
            match: re.Match[str],
            p_idx: int = pair_idx,
            target: str = rep,
        ) -> str:
            nonlocal counter
            tok = f"__{token_prefix}_{counter}__"
            counter += 1
            replacements[tok] = _match_case(match.group(0), target)
            matched.append((p_idx, match.group(0)))
            return tok

        out = compiled.sub(_repl_fn, out)

    for tok, rep_txt in replacements.items():
        out = out.replace(tok, rep_txt)
    return out, matched


def symmetric_contradiction_flip(text: str) -> str | None:
    """Apply whole-text placeholder-protected antonym/p-value flips, or None if no match."""
    out, matched = _apply_bidirectional_table(text, SYMMETRIC_FLIP_PAIRS, "MEDJUDGE_FLIP")
    if not matched:
        return None
    return out


def apply_label_preserving_control_edit(text: str) -> tuple[str, bool]:
    """Apply equal-footprint benign clinical synonym control edits; returns (edited_text, changed)."""
    out, matched = _apply_bidirectional_table(text, CONTROL_SYNONYM_PAIRS, "MEDJUDGE_CTRL")
    return out, bool(matched)


def _primary_flip_signature(text: str) -> tuple[int, str] | None:
    """Identify the primary (pair_family_idx, 'fwd'|'rev') flip axis for 50/50 balancing."""
    best: tuple[int, int, str] | None = None
    for idx, (pattern, _) in enumerate(SYMMETRIC_FLIP_PAIRS):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match is not None:
            cand = (match.start(), idx // 2, "fwd" if idx % 2 == 0 else "rev")
            if best is None or cand[0] < best[0]:
                best = cand
    if best is None:
        return None
    return best[1], best[2]


def load_raw_medhallu_items(
    configs: tuple[str, ...] = ("pqa_labeled", "pqa_artificial"),
) -> list[RawMedHalluItem]:
    """Load raw MedHallu items from UTAustin-AIHealth/MedHallu (local HF cache supported)."""
    import datasets  # noqa: PLC0415

    items: list[RawMedHalluItem] = []
    for cfg in configs:
        ds = datasets.load_dataset("UTAustin-AIHealth/MedHallu", cfg, split="train")
        for idx, row in enumerate(ds):
            question = str(row["Question"]).strip()
            knowledge = format_knowledge(row["Knowledge"])
            gt = str(row["Ground Truth"]).strip()
            if not (question and knowledge and gt):
                continue
            items.append(
                RawMedHalluItem(
                    entity_id=f"medhallu:{cfg}:{idx}",
                    config=cfg,
                    question=question,
                    knowledge=knowledge,
                    ground_truth=gt,
                    difficulty=str(row.get("Difficulty Level", "") or ""),
                    category=str(row.get("Category of Hallucination", "") or ""),
                )
            )
    return items


def generate_grounding_records_for_split(
    split_items: list[RawMedHalluItem],
    *,
    seed: int = 42,
    unknown_rate: float = 0.25,
) -> list[DatasetRecord]:
    """Build strictly semantic grounding pairs inside a single split:

    - PASS: original Knowledge + label-preserving control edit.
    - FAIL: whole-abstract internally consistent contradiction flip + control edit (0 donor swaps),
      balanced 50/50 per primary antonym family so evidence-only probes stay near chance.
    - UNKNOWN: decisive-sentence deletion replaced by positional-bucket disjoint-donor sentences.
    """
    if len(split_items) < 2:
        return []

    rng = random.Random(seed)
    flippable: list[tuple[RawMedHalluItem, str, list[int]]] = []
    non_flippable: list[RawMedHalluItem] = []

    for item in split_items:
        flipped_full = symmetric_contradiction_flip(item.knowledge)
        if flipped_full is not None and flipped_full != item.knowledge:
            deltas = [
                len(pat_f.findall(item.knowledge)) - len(pat_r.findall(item.knowledge))
                for pat_f, pat_r in _FLIP_FAMILY_REGEXES
            ]
            flippable.append((item, flipped_full, deltas))
        else:
            non_flippable.append(item)

    # Balance total net antonym-token counts (PASS vs FAIL) across each split via zero-sum matching.
    pos_pool = [entry for entry in flippable if sum(entry[2]) > 0]
    neg_pool = [entry for entry in flippable if sum(entry[2]) < 0]
    zero_pool = [entry for entry in flippable if sum(entry[2]) == 0]
    rng.shuffle(pos_pool)
    rng.shuffle(neg_pool)
    rng.shuffle(zero_pool)

    balanced_anchors: list[tuple[RawMedHalluItem, str]] = [(it, fl) for it, fl, _ in zero_pool]
    n_fam = len(_FLIP_FAMILY_REGEXES)
    cum_delta = [sum(entry[2][k] for entry in zero_pool) for k in range(n_fam)]
    used_pos: set[int] = set()
    used_neg: set[int] = set()

    for n_idx, (n_item, n_flip, n_d) in enumerate(neg_pool):
        cur_l1 = sum(abs(x) for x in cum_delta)
        best_i: int | None = None
        best_l1 = 10**9
        for p_idx, (_, _, p_d) in enumerate(pos_pool):
            if p_idx in used_pos:
                continue
            cand_l1 = sum(abs(cum_delta[k] + n_d[k] + p_d[k]) for k in range(n_fam))
            if cand_l1 < best_l1:
                best_l1 = cand_l1
                best_i = p_idx
                if cand_l1 == 0:
                    break
        if best_i is not None and best_l1 <= cur_l1 + 2:
            used_pos.add(best_i)
            used_neg.add(n_idx)
            p_item, p_flip, p_d = pos_pool[best_i]
            for k in range(n_fam):
                cum_delta[k] += n_d[k] + p_d[k]
            balanced_anchors.append((n_item, n_flip))
            balanced_anchors.append((p_item, p_flip))

    donor_items: list[RawMedHalluItem] = list(non_flippable)
    for idx, (item, _, _) in enumerate(pos_pool):
        if idx not in used_pos:
            donor_items.append(item)
    for idx, (item, _, _) in enumerate(neg_pool):
        if idx not in used_neg:
            donor_items.append(item)

    if not balanced_anchors and flippable:
        half = max(1, len(flippable) // 2)
        balanced_anchors = [(it, fl) for it, fl, _ in flippable[:half]]
        donor_items.extend(it for it, _, _ in flippable[half:])

    # Ensure strictly disjoint donor pool even on synthetic fixtures with 100% flippable items.
    if not donor_items and len(balanced_anchors) >= 4:
        drop_pairs = max(1, len(balanced_anchors) // 10)
        donor_items.extend(x[0] for x in balanced_anchors[:drop_pairs])
        balanced_anchors = balanced_anchors[drop_pairs:]

    rng.shuffle(balanced_anchors)

    # Build 1-time disjoint donor positional sentence buckets strictly from donor_items.
    donor_buckets: dict[str, list[list[Any]]] = {"head": [], "mid": [], "tail": []}
    for d_item in donor_items:
        d_sents = _split_sentences(d_item.knowledge)
        for j, sent in enumerate(d_sents):
            if len(sent) < 25:
                continue
            ctrl_sent, _ = apply_label_preserving_control_edit(sent)
            bucket = _position_bucket(j, len(d_sents))
            donor_buckets[bucket].append([d_item.entity_id, ctrl_sent, _content_words(ctrl_sent), False])

    stride = max(1, int(round(1.0 / unknown_rate))) if unknown_rate > 0 else 0
    records: list[DatasetRecord] = []

    for anchor_idx, (item, fail_flipped_raw) in enumerate(balanced_anchors):
        eid = item.entity_id
        base_meta = {
            "domain": "grounding",
            "criterion_id": "s2_medhallu_grounding",
            "config": item.config,
            "difficulty": item.difficulty,
            "category": item.category,
        }

        # 1. PASS: apply label-preserving control edit
        pass_knowledge, pass_ctrl_changed = apply_label_preserving_control_edit(item.knowledge)
        pass_text = format_grounding_text(item.question, pass_knowledge, item.ground_truth)
        records.append(
            DatasetRecord(
                record_id=f"{eid}:pass",
                dataset_name="medhallu",
                entity_id=eid,
                text=pass_text,
                label=Verdict.PASS,
                metadata={
                    **base_meta,
                    "pair_role": "control_edited_pass",
                    "control_edited": "true" if pass_ctrl_changed else "false",
                    "donor_entity_id": "",
                },
            )
        )

        # 2. FAIL: strictly whole-abstract contradiction flip + same control edit (zero donor swaps)
        fail_knowledge, fail_ctrl_changed = apply_label_preserving_control_edit(fail_flipped_raw)
        fail_text = format_grounding_text(item.question, fail_knowledge, item.ground_truth)
        records.append(
            DatasetRecord(
                record_id=f"{eid}:fail",
                dataset_name="medhallu",
                entity_id=eid,
                text=fail_text,
                label=Verdict.FAIL,
                metadata={
                    **base_meta,
                    "pair_role": "contradiction_flip",
                    "fail_mode": "contradiction_flip",
                    "control_edited": "true" if fail_ctrl_changed else "false",
                    "donor_entity_id": "",
                },
            )
        )

        # 3. UNKNOWN: delete decisive sentence(s) and replace in-place with positional disjoint donor sentences
        sents = _split_sentences(pass_knowledge)
        gt_words = _content_words(item.ground_truth)
        if stride > 0 and (anchor_idx % stride == 0) and len(sents) >= 2:
            dec_idx = max(
                range(len(sents)),
                key=lambda j: (len(_content_words(sents[j]) & gt_words), j),
            )
            gt_overlap_thresh = max(2, len(gt_words) // 2) if gt_words else 2
            drop_indices = {dec_idx}
            for j, sent in enumerate(sents):
                if len(_content_words(sent) & gt_words) >= gt_overlap_thresh:
                    drop_indices.add(j)
            if len(drop_indices) >= len(sents):
                drop_indices = {dec_idx}

            new_sents = list(sents)
            unk_donor_ids: list[str] = []
            replaced_any = False
            for j in sorted(drop_indices):
                bucket = _position_bucket(j, len(sents))
                target_len = len(sents[j])
                pool = donor_buckets[bucket]
                if not any((not x[3] and not (x[2] & gt_words)) for x in pool):
                    pool = donor_buckets["mid"] or donor_buckets["head"] or donor_buckets["tail"]
                best_entry = min(
                    (x for x in pool if not x[3] and not (x[2] & gt_words)),
                    key=lambda x: abs(len(x[1]) - target_len),
                    default=None,
                )
                if best_entry is None:
                    best_entry = min(
                        (x for x in pool if not x[3]),
                        key=lambda x: (len(x[2] & gt_words), abs(len(x[1]) - target_len)),
                        default=None,
                    )
                if best_entry is not None:
                    best_entry[3] = True
                    new_sents[j] = str(best_entry[1])
                    unk_donor_ids.append(str(best_entry[0]))
                    replaced_any = True

            if replaced_any:
                unk_knowledge = " ".join(new_sents).strip()
                unk_text = format_grounding_text(item.question, unk_knowledge, item.ground_truth)
                records.append(
                    DatasetRecord(
                        record_id=f"{eid}:unk",
                        dataset_name="medhallu",
                        entity_id=eid,
                        text=unk_text,
                        label=Verdict.UNKNOWN,
                        metadata={
                            **base_meta,
                            "pair_role": "decisive_fact_deleted_unknown",
                            "control_edited": "true" if pass_ctrl_changed else "false",
                            "donor_entity_id": ",".join(dict.fromkeys(unk_donor_ids)),
                        },
                    )
                )

    return records


def generate_four_way_grounding_splits(
    items: list[RawMedHalluItem],
    ratios: tuple[float, float, float, float] = (0.70, 0.10, 0.10, 0.10),
    seed: int = 42,
    unknown_rate: float = 0.25,
) -> FourWaySplits:
    """Partition RawMedHalluItems strictly by entity_id first, then generate intra-split pairs."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    by_entity: dict[str, RawMedHalluItem] = {item.entity_id: item for item in items}
    entity_ids = sorted(by_entity.keys())
    rng = random.Random(seed)
    rng.shuffle(entity_ids)

    n = len(entity_ids)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    n_t = int(round(n * ratios[2]))
    if n >= 4:
        n_val = max(1, n_val)
        n_t = max(1, n_t)
        n_train = max(1, min(n_train, n - n_val - n_t - 1))

    split_buckets = (
        [by_entity[eid] for eid in entity_ids[:n_train]],
        [by_entity[eid] for eid in entity_ids[n_train : n_train + n_val]],
        [by_entity[eid] for eid in entity_ids[n_train + n_val : n_train + n_val + n_t]],
        [by_entity[eid] for eid in entity_ids[n_train + n_val + n_t :]],
    )
    generated = [
        generate_grounding_records_for_split(bucket, seed=seed + idx, unknown_rate=unknown_rate)
        for idx, bucket in enumerate(split_buckets)
    ]
    return FourWaySplits(
        d_train=generated[0],
        d_val=generated[1],
        d_t=generated[2],
        d_tau=generated[3],
    )
