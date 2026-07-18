"""Leakage-aware offline evaluation for held-out samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .engine import IdentityEngine
from .models import SampleRecord


@dataclass(frozen=True)
class EvaluationRow:
    file: str
    source_group: str
    expected_positive: bool
    match_level: str
    predicted_positive: bool
    abstained: bool
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def evaluate(engine: IdentityEngine, samples: list[SampleRecord]) -> dict[str, Any]:
    rows: list[EvaluationRow] = []
    for sample in samples:
        analysis = engine.analyze(sample.path.read_bytes())
        best = analysis.best_candidate
        match_level = best.match_level if best else "unknown"
        rows.append(
            EvaluationRow(
                file=sample.file,
                source_group=sample.source_group,
                expected_positive=sample.role == "evaluation_positive",
                match_level=match_level,
                predicted_positive=match_level in {"confirmed", "likely"},
                abstained=match_level in {"possible", "unknown"},
                confidence=float(best.confidence if best else 0.0),
            )
        )

    true_positive = sum(row.expected_positive and row.predicted_positive for row in rows)
    false_positive = sum(not row.expected_positive and row.predicted_positive for row in rows)
    false_negative = sum(row.expected_positive and not row.predicted_positive for row in rows)
    true_negative = sum(not row.expected_positive and not row.predicted_positive for row in rows)
    abstained = sum(row.abstained for row in rows)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    negative_total = sum(not row.expected_positive for row in rows)
    false_positive_rate = false_positive / negative_total if negative_total else 0.0
    return {
        "sample_count": len(rows),
        "metrics": {
            "precision": precision,
            "recall": recall,
            "false_positive_rate": false_positive_rate,
            "abstention_rate": abstained / len(rows) if rows else 0.0,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
            "abstained": abstained,
        },
        "rows": [row.to_dict() for row in rows],
    }
