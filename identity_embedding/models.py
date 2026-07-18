"""Core data models for identity recognition."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

ONLINE_SAMPLE_ROLES = {"positive", "hard_negative"}
EVALUATION_SAMPLE_ROLES = {"evaluation_positive", "evaluation_negative"}
KNOWN_SAMPLE_ROLES = ONLINE_SAMPLE_ROLES | EVALUATION_SAMPLE_ROLES | {"unreviewed"}


@dataclass(frozen=True)
class IdentityDescriptor:
    """Stable identity metadata from the sample manifest."""

    identity_id: str
    name: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class SampleRecord:
    """One curated image and its data-governance metadata."""

    file: str
    path: Path
    role: str
    tier: str
    weight: float
    source_group: str
    description: str
    sha256: str
    source_url: str = ""

    @property
    def online(self) -> bool:
        return self.role in ONLINE_SAMPLE_ROLES

    @property
    def evaluation(self) -> bool:
        return self.role in EVALUATION_SAMPLE_ROLES

    def public_metadata(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "role": self.role,
            "tier": self.tier,
            "weight": self.weight,
            "source_group": self.source_group,
            "description": self.description,
            "sha256": self.sha256,
            "source_url": self.source_url,
        }


@dataclass
class CharacterCandidate:
    """A single-character crop produced by the detector."""

    index: int
    bbox: tuple[int, int, int, int]
    detection_kind: str
    detection_confidence: float
    image: Image.Image = field(repr=False, compare=False)

    def public_metadata(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "bbox": list(self.bbox),
            "detection_kind": self.detection_kind,
            "detection_confidence": round(float(self.detection_confidence), 6),
            "width": self.image.width,
            "height": self.image.height,
        }


@dataclass(frozen=True)
class Neighbor:
    """A nearest curated sample and its CCIP distance."""

    file: str
    role: str
    tier: str
    distance: float
    source_group: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "role": self.role,
            "tier": self.tier,
            "distance": round(float(self.distance), 6),
            "source_group": self.source_group,
            "description": self.description,
        }


@dataclass
class CandidateAnalysis:
    """Embedding-gate output for one detected character."""

    candidate: CharacterCandidate
    match_level: str
    confidence: float
    self_score: float
    is_self: bool
    requires_vlm_review: bool
    positive_distance: float | None
    nearest_positive_distance: float | None
    prototype_distance: float | None
    hard_negative_distance: float | None
    contrast_margin: float | None
    positive_support: int
    positive_threshold: float
    possible_threshold: float
    reject_threshold: float
    positive_neighbors: list[Neighbor]
    hard_negative_neighbors: list[Neighbor]
    reason: str
    gate_reason: str
    vlm_review: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.candidate.public_metadata(),
            "match_level": self.match_level,
            "confidence": round(float(self.confidence), 6),
            "self_score": round(float(self.self_score), 6),
            "is_self": self.is_self,
            "requires_vlm_review": self.requires_vlm_review,
            "positive_distance": _round_optional(self.positive_distance),
            "nearest_positive_distance": _round_optional(self.nearest_positive_distance),
            "prototype_distance": _round_optional(self.prototype_distance),
            "hard_negative_distance": _round_optional(self.hard_negative_distance),
            "contrast_margin": _round_optional(self.contrast_margin),
            "positive_support": self.positive_support,
            "thresholds": {
                "positive": round(float(self.positive_threshold), 6),
                "possible": round(float(self.possible_threshold), 6),
                "reject": round(float(self.reject_threshold), 6),
            },
            "positive_neighbors": [item.to_dict() for item in self.positive_neighbors],
            "hard_negative_neighbors": [item.to_dict() for item in self.hard_negative_neighbors],
            "reason": self.reason,
            "gate_reason": self.gate_reason,
            "vlm_review": self.vlm_review,
        }


@dataclass
class IdentityAnalysis:
    """Complete result for one source image."""

    identity: IdentityDescriptor
    source_sha256: str
    candidates: list[CandidateAnalysis]
    best_candidate_index: int | None
    exact_match: SampleRecord | None
    backend: str
    detector: str
    index_stats: dict[str, Any]
    elapsed_ms: float

    @property
    def best_candidate(self) -> CandidateAnalysis | None:
        if self.best_candidate_index is None:
            return None
        for candidate in self.candidates:
            if candidate.candidate.index == self.best_candidate_index:
                return candidate
        return None

    def to_dict(self) -> dict[str, Any]:
        best = self.best_candidate
        return {
            "success": True,
            "identity": {
                "id": self.identity.identity_id,
                "name": self.identity.name,
                "aliases": list(self.identity.aliases),
            },
            "source_sha256": self.source_sha256,
            "backend": self.backend,
            "detector": self.detector,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "index_stats": dict(self.index_stats),
            "exact_match": self.exact_match.public_metadata() if self.exact_match else None,
            "best_candidate_index": self.best_candidate_index,
            "match_level": best.match_level if best else "unknown",
            "confidence": round(float(best.confidence), 6) if best else 0.0,
            "is_self": bool(best.is_self) if best else False,
            "requires_vlm_review": bool(best.requires_vlm_review) if best else False,
            "candidates": [item.to_dict() for item in self.candidates],
        }


def _round_optional(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)
