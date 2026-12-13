"""Loader and SHA-256 validator for versioned YAML rubrics."""

from __future__ import annotations

import warnings
from pathlib import Path

import yaml

from medjudge.schemas.models import QuarantinedRubricError, RubricCriterion


class RubricRegistry:
    """In-memory index of validated RubricCriterion objects."""

    def __init__(self, criteria: list[RubricCriterion] | None = None) -> None:
        self._by_id: dict[str, RubricCriterion] = {}
        for item in criteria or []:
            self.register(item)

    def register(self, criterion: RubricCriterion) -> None:
        self._by_id[criterion.id] = criterion

    def get(
        self,
        criterion_id: str,
        *,
        allow_quarantined: bool | None = None,
    ) -> RubricCriterion:
        if criterion_id not in self._by_id:
            raise KeyError(f"Unknown rubric criterion: '{criterion_id}'")
        criterion = self._by_id[criterion_id]
        is_quarantined = (
            criterion.status == "quarantined_passthrough" or not criterion.active_in_router
        )
        if is_quarantined:
            if allow_quarantined is False:
                raise QuarantinedRubricError(
                    f"Rubric '{criterion_id}' is quarantined (status={criterion.status}, "
                    f"active_in_router={criterion.active_in_router}); pass allow_quarantined=True to opt in."
                )
            if allow_quarantined is None:
                warnings.warn(
                    f"Rubric '{criterion_id}' is quarantined_passthrough (active_in_router=False); "
                    "pass allow_quarantined=True to suppress this warning.",
                    UserWarning,
                    stacklevel=2,
                )
        return criterion

    def list_all(self) -> list[RubricCriterion]:
        return list(self._by_id.values())

    def list_active(self) -> list[RubricCriterion]:
        return [
            c
            for c in self._by_id.values()
            if c.status == "active" and c.active_in_router
        ]

    def __len__(self) -> int:
        return len(self._by_id)


def load_rubrics_from_yaml(
    path: str | Path,
    *,
    include_quarantined: bool = True,
) -> RubricRegistry:
    """Load and SHA-256 validate rubric criteria from a YAML file."""
    yaml_path = Path(path)
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "criteria" not in raw:
        raise ValueError(f"Rubric YAML '{yaml_path}' must contain a top-level 'criteria' list")

    criteria: list[RubricCriterion] = []
    for entry in raw["criteria"]:
        criterion = RubricCriterion.model_validate(entry)
        if not include_quarantined and (
            criterion.status == "quarantined_passthrough" or not criterion.active_in_router
        ):
            continue
        criteria.append(criterion)
    return RubricRegistry(criteria)


def load_default_rubrics(*, include_quarantined: bool = True) -> RubricRegistry:
    """Load the bundled MedJudge-S1 default rubric catalog."""
    default_path = Path(__file__).resolve().parent / "default_rubrics.yaml"
    return load_rubrics_from_yaml(default_path, include_quarantined=include_quarantined)
