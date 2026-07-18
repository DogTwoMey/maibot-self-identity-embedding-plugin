"""Detection, CCIP retrieval and conservative identity gating."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .backend import EmbeddingBackend
from .detector import CharacterDetector
from .index import EmbeddingIndex, IndexBuilder
from .manifest import IdentitySampleLibrary
from .models import CandidateAnalysis, CharacterCandidate, IdentityAnalysis, Neighbor, SampleRecord


@dataclass(frozen=True)
class GateConfig:
    """Calibratable thresholds expressed in CCIP distance units."""

    positive_threshold: float = 0.0
    possible_threshold_multiplier: float = 1.40
    reject_threshold_multiplier: float = 2.00
    min_contrast_margin: float = 0.06
    hard_negative_override_margin: float = 0.02
    min_positive_support: int = 2
    prototype_weight: float = 0.30
    allow_confirm_without_hard_negatives: bool = False
    nearest_neighbors: int = 3


class IdentityEngine:
    """Standalone identity engine with no MaiBot dependency."""

    def __init__(
        self,
        *,
        library: IdentitySampleLibrary,
        backend: EmbeddingBackend,
        detector: CharacterDetector,
        index_builder: IndexBuilder,
        gate: GateConfig,
        max_image_pixels: int = 40_000_000,
    ) -> None:
        self.library = library
        self.backend = backend
        self.detector = detector
        self.index_builder = index_builder
        self.gate = gate
        self.max_image_pixels = max(1_000_000, int(max_image_pixels))
        self._index: EmbeddingIndex | None = None

    @property
    def index_loaded(self) -> bool:
        return self._index is not None

    def index_stats(self, index: EmbeddingIndex) -> dict[str, Any]:
        return self._index_stats(index)

    def ensure_index(self, force: bool = False) -> EmbeddingIndex:
        if self._index is not None and not force:
            return self._index
        self._index = self.index_builder.load_or_build(self.library, force=force)
        return self._index

    def analyze(self, image_bytes: bytes) -> IdentityAnalysis:
        started = perf_counter()
        source_digest = sha256(image_bytes).hexdigest()
        exact_sample = self.library.find_exact_online(source_digest)
        if exact_sample is not None:
            exact_threshold = max(0.0, float(self.gate.positive_threshold))
            exact_candidate = _build_exact_candidate(exact_sample, self._decode_image(image_bytes), exact_threshold)
            return IdentityAnalysis(
                identity=self.library.identity,
                source_sha256=source_digest,
                candidates=[exact_candidate],
                best_candidate_index=1,
                exact_match=exact_sample,
                backend=self.backend.fingerprint,
                detector=self.detector.name,
                index_stats={
                    "sample_count": len(self.library.online_samples),
                    "positive_count": sum(sample.role == "positive" for sample in self.library.online_samples),
                    "hard_negative_count": sum(
                        sample.role == "hard_negative" for sample in self.library.online_samples
                    ),
                    "exact_hash_short_circuit": True,
                },
                elapsed_ms=(perf_counter() - started) * 1000.0,
            )

        index = self.ensure_index()
        source_image = self._decode_image(image_bytes)
        candidates = self.detector.detect(source_image)
        if not candidates:
            return IdentityAnalysis(
                identity=self.library.identity,
                source_sha256=source_digest,
                candidates=[],
                best_candidate_index=None,
                exact_match=None,
                backend=self.backend.fingerprint,
                detector=self.detector.name,
                index_stats=self._index_stats(index),
                elapsed_ms=(perf_counter() - started) * 1000.0,
            )

        candidate_features = self.backend.extract_features([candidate.image for candidate in candidates])
        analyses = [
            self._score_candidate(candidate, candidate_features[position], index)
            for position, candidate in enumerate(candidates)
        ]
        best_candidate = max(analyses, key=_candidate_rank)
        return IdentityAnalysis(
            identity=self.library.identity,
            source_sha256=source_digest,
            candidates=analyses,
            best_candidate_index=best_candidate.candidate.index,
            exact_match=None,
            backend=self.backend.fingerprint,
            detector=self.detector.name,
            index_stats=self._index_stats(index),
            elapsed_ms=(perf_counter() - started) * 1000.0,
        )

    def apply_vlm_review(self, analysis: IdentityAnalysis, review: dict[str, Any]) -> IdentityAnalysis:
        candidate = analysis.best_candidate
        if candidate is None or not candidate.requires_vlm_review:
            return analysis

        review_level = _normalize_review_level(review.get("match_level"))
        component_scores = review.get("component_scores") if isinstance(review.get("component_scores"), dict) else {}
        visible_conflict = _has_visible_component_conflict(component_scores)
        original_level = candidate.match_level

        if review_level in {"not_self", "unlikely"} or visible_conflict:
            candidate.match_level = "unlikely" if original_level != "not_self" else "not_self"
            candidate.is_self = False
            candidate.confidence = max(candidate.confidence, 0.76)
            candidate.reason = str(review.get("reason") or "VLM 分项复核发现明显视觉冲突。").strip()
        elif (
            review_level in {"confirmed", "likely"}
            and original_level in {"likely", "possible"}
            and candidate.positive_distance is not None
            and candidate.positive_distance <= candidate.possible_threshold
        ):
            candidate.match_level = "likely"
            candidate.is_self = True
            candidate.confidence = max(candidate.confidence, 0.78)
            candidate.reason = str(review.get("reason") or "嵌入灰区经可见外形分项复核后倾向本人。").strip()
        else:
            candidate.match_level = "possible"
            candidate.is_self = False
            candidate.confidence = min(max(candidate.confidence, 0.50), 0.69)
            candidate.reason = str(review.get("reason") or "视觉分项仍不足以完成确认。").strip()

        candidate.requires_vlm_review = False
        candidate.vlm_review = dict(review)
        return analysis

    def _score_candidate(
        self,
        candidate: CharacterCandidate,
        candidate_feature: np.ndarray,
        index: EmbeddingIndex,
    ) -> CandidateAnalysis:
        positive_indices = index.positive_indices
        hard_negative_indices = index.hard_negative_indices
        if not positive_indices:
            raise RuntimeError("在线索引缺少 positive 样本。")

        positive_features = index.features[positive_indices]
        positive_samples = [index.samples[index_value] for index_value in positive_indices]
        prototype = _weighted_prototype(positive_features, positive_samples)
        distance_features = np.vstack([candidate_feature, index.features, prototype]).astype(np.float32)
        distance_matrix = self.backend.pairwise_distances(distance_features)
        sample_distances = distance_matrix[0, 1 : 1 + len(index.samples)]
        prototype_distance = float(distance_matrix[0, -1])

        positive_distances = [(index_value, float(sample_distances[index_value])) for index_value in positive_indices]
        positive_distances.sort(key=lambda item: item[1])
        hard_distances = [(index_value, float(sample_distances[index_value])) for index_value in hard_negative_indices]
        hard_distances.sort(key=lambda item: item[1])

        nearest_positive_distance = positive_distances[0][1]
        prototype_weight = min(1.0, max(0.0, float(self.gate.prototype_weight)))
        positive_distance = nearest_positive_distance * (1.0 - prototype_weight) + prototype_distance * prototype_weight
        hard_negative_distance = hard_distances[0][1] if hard_distances else None
        contrast_margin = hard_negative_distance - positive_distance if hard_negative_distance is not None else None

        threshold = self._threshold()
        possible_threshold = threshold * max(1.0, self.gate.possible_threshold_multiplier)
        reject_threshold = threshold * max(
            self.gate.possible_threshold_multiplier,
            self.gate.reject_threshold_multiplier,
        )
        positive_support = sum(distance <= possible_threshold for _, distance in positive_distances)
        gate_result = self._gate(
            positive_distance=positive_distance,
            nearest_positive_distance=nearest_positive_distance,
            hard_negative_distance=hard_negative_distance,
            contrast_margin=contrast_margin,
            positive_support=positive_support,
            positive_threshold=threshold,
            possible_threshold=possible_threshold,
            reject_threshold=reject_threshold,
        )

        positive_neighbors = _neighbors(
            positive_distances,
            index.samples,
            limit=self.gate.nearest_neighbors,
        )
        hard_neighbors = _neighbors(
            hard_distances,
            index.samples,
            limit=self.gate.nearest_neighbors,
        )
        return CandidateAnalysis(
            candidate=candidate,
            match_level=gate_result[0],
            confidence=gate_result[1],
            self_score=gate_result[2],
            is_self=gate_result[0] == "confirmed",
            requires_vlm_review=gate_result[0] in {"likely", "possible"},
            positive_distance=positive_distance,
            nearest_positive_distance=nearest_positive_distance,
            prototype_distance=prototype_distance,
            hard_negative_distance=hard_negative_distance,
            contrast_margin=contrast_margin,
            positive_support=positive_support,
            positive_threshold=threshold,
            possible_threshold=possible_threshold,
            reject_threshold=reject_threshold,
            positive_neighbors=positive_neighbors,
            hard_negative_neighbors=hard_neighbors,
            reason=gate_result[3],
            gate_reason=gate_result[3],
        )

    def _gate(
        self,
        *,
        positive_distance: float,
        nearest_positive_distance: float,
        hard_negative_distance: float | None,
        contrast_margin: float | None,
        positive_support: int,
        positive_threshold: float,
        possible_threshold: float,
        reject_threshold: float,
    ) -> tuple[str, float, float, str]:
        self_score = _distance_to_self_score(positive_distance, reject_threshold)
        hard_is_closer = contrast_margin is not None and contrast_margin <= -self.gate.hard_negative_override_margin
        if hard_is_closer and hard_negative_distance is not None and hard_negative_distance <= possible_threshold:
            return "not_self", max(0.80, 1.0 - self_score), self_score, "目标更接近已确认的困难负样本。"
        if positive_distance >= reject_threshold:
            return "unlikely", max(0.72, 1.0 - self_score), self_score, "与正样本原型和近邻的距离均过大。"

        has_margin = contrast_margin is None or contrast_margin >= self.gate.min_contrast_margin
        enough_support = positive_support >= max(1, self.gate.min_positive_support)
        strong_positive = positive_distance <= positive_threshold and nearest_positive_distance <= positive_threshold
        hard_negative_required = hard_negative_distance is not None or self.gate.allow_confirm_without_hard_negatives
        if strong_positive and enough_support and has_margin and hard_negative_required:
            return "confirmed", max(0.90, self_score), self_score, "CCIP 正样本距离、支持数和正负余量均达到确认门槛。"
        if positive_distance <= possible_threshold and positive_support >= 1 and not hard_is_closer:
            return "likely", max(0.70, min(0.89, self_score)), self_score, "嵌入倾向正样本，但需视觉分项复核后再确认。"
        return "possible", min(0.69, max(0.45, self_score)), self_score, "嵌入位于灰区，不能只凭近邻距离完成身份确认。"

    def _threshold(self) -> float:
        configured = float(self.gate.positive_threshold)
        return configured if configured > 0.0 else float(self.backend.default_threshold())

    def _decode_image(self, image_bytes: bytes) -> Image.Image:
        if not image_bytes:
            raise ValueError("目标图片为空。")
        try:
            with Image.open(BytesIO(image_bytes)) as source:
                width, height = source.size
                if width <= 0 or height <= 0 or width * height > self.max_image_pixels:
                    raise ValueError(f"图片像素数量超出限制：{width}x{height}")
                return ImageOps.exif_transpose(source).convert("RGB").copy()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError(f"无法解析目标图片：{exc}") from exc

    @staticmethod
    def _index_stats(index: EmbeddingIndex) -> dict[str, Any]:
        return {
            "sample_count": len(index.samples),
            "positive_count": len(index.positive_indices),
            "hard_negative_count": len(index.hard_negative_indices),
            "feature_dimension": int(index.features.shape[1]),
            **index.build_stats,
        }


def _weighted_prototype(features: np.ndarray, samples: Sequence[SampleRecord]) -> np.ndarray:
    weights = np.asarray([sample.weight for sample in samples], dtype=np.float32)
    normalized_features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    prototype = np.average(normalized_features, axis=0, weights=weights)
    return (prototype / max(float(np.linalg.norm(prototype)), 1e-12)).astype(np.float32)


def _neighbors(
    distances: Sequence[tuple[int, float]],
    samples: Sequence[SampleRecord],
    *,
    limit: int,
) -> list[Neighbor]:
    result: list[Neighbor] = []
    for sample_index, distance in distances[: max(0, int(limit))]:
        sample = samples[sample_index]
        result.append(
            Neighbor(
                file=sample.file,
                role=sample.role,
                tier=sample.tier,
                distance=distance,
                source_group=sample.source_group,
                description=sample.description,
            )
        )
    return result


def _build_exact_candidate(sample: SampleRecord, image: Image.Image, threshold: float) -> CandidateAnalysis:
    is_positive = sample.role == "positive"
    level = "confirmed" if is_positive else "not_self"
    reason = "目标图片与人工确认的正样本原图完全一致。" if is_positive else "目标图片与困难负样本原图完全一致。"
    return CandidateAnalysis(
        candidate=CharacterCandidate(
            index=1,
            bbox=(0, 0, image.width, image.height),
            detection_kind="exact_hash",
            detection_confidence=1.0,
            image=image,
        ),
        match_level=level,
        confidence=1.0,
        self_score=1.0 if is_positive else 0.0,
        is_self=is_positive,
        requires_vlm_review=False,
        positive_distance=0.0 if is_positive else None,
        nearest_positive_distance=0.0 if is_positive else None,
        prototype_distance=0.0 if is_positive else None,
        hard_negative_distance=0.0 if not is_positive else None,
        contrast_margin=None,
        positive_support=1 if is_positive else 0,
        positive_threshold=threshold,
        possible_threshold=threshold,
        reject_threshold=threshold,
        positive_neighbors=[],
        hard_negative_neighbors=[],
        reason=reason,
        gate_reason=reason,
    )


def _distance_to_self_score(distance: float, reject_threshold: float) -> float:
    return min(1.0, max(0.0, 1.0 - distance / max(reject_threshold, 1e-9)))


def _candidate_rank(candidate: CandidateAnalysis) -> tuple[int, float, float]:
    level_rank = {"not_self": 0, "unlikely": 1, "possible": 2, "likely": 3, "confirmed": 4}
    return (
        level_rank.get(candidate.match_level, 0),
        candidate.self_score,
        candidate.candidate.detection_confidence,
    )


def _normalize_review_level(value: Any) -> str:
    normalized = str(value or "possible").strip().lower()
    aliases = {"确定": "confirmed", "很像": "likely", "可能": "possible", "不太像": "unlikely", "不是": "not_self"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"confirmed", "likely", "possible", "unlikely", "not_self"}:
        return "possible"
    return normalized


def _has_visible_component_conflict(component_scores: dict[str, Any]) -> bool:
    visible_scores: list[float] = []
    for key in ("hair_accessory", "eyes", "clothing"):
        item = component_scores.get(key)
        if not isinstance(item, dict) or item.get("visible") is False:
            continue
        try:
            visible_scores.append(float(item.get("score")))
        except (TypeError, ValueError):
            continue
    return bool(visible_scores) and (min(visible_scores) < 0.30 or sum(score < 0.45 for score in visible_scores) >= 2)
