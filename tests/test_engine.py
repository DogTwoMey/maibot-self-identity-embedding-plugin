from __future__ import annotations

from identity_embedding.engine import IdentityEngine
from identity_embedding.index import IndexBuilder, IndexStore

from .helpers import (
    FakeEmbeddingBackend,
    build_engine,
    image_bytes,
    sample_entry,
    write_image,
    write_manifest,
)


def test_exact_positive_short_circuits_detector_and_backend(tmp_path) -> None:
    exact_bytes = write_image(tmp_path / "images" / "positive.png", (255, 0, 0))
    library = write_manifest(
        tmp_path,
        [sample_entry("positive.png", "positive", "positive-source")],
    )
    backend = FakeEmbeddingBackend(fail_on_use=True)
    engine = IdentityEngine(
        library=library,
        backend=backend,
        detector=_FailingDetector(),
        index_builder=IndexBuilder(backend, IndexStore(tmp_path / "cache")),
        gate=build_engine(tmp_path, library, FakeEmbeddingBackend()).gate,
    )

    result = engine.analyze(exact_bytes)

    assert result.best_candidate is not None
    assert result.best_candidate.match_level == "confirmed"
    assert result.index_stats["exact_hash_short_circuit"] is True


def test_without_hard_negatives_non_exact_match_cannot_confirm(tmp_path) -> None:
    _write_positive_pair(tmp_path)
    library = write_manifest(
        tmp_path,
        [
            sample_entry("positive-1.png", "positive", "positive-1-source"),
            sample_entry("positive-2.png", "positive", "positive-2-source"),
        ],
    )
    engine = build_engine(tmp_path, library, FakeEmbeddingBackend())

    result = engine.analyze(image_bytes((253, 8, 0)))

    assert result.best_candidate is not None
    assert result.best_candidate.match_level == "likely"
    assert result.best_candidate.is_self is False
    assert result.best_candidate.requires_vlm_review is True


def test_hard_negative_margin_allows_strong_confirmation(tmp_path) -> None:
    _write_positive_pair(tmp_path)
    write_image(tmp_path / "images" / "hard.png", (0, 255, 0))
    library = write_manifest(
        tmp_path,
        [
            sample_entry("positive-1.png", "positive", "positive-1-source"),
            sample_entry("positive-2.png", "positive", "positive-2-source"),
            sample_entry("hard.png", "hard_negative", "hard-source", tier="hard-negative"),
        ],
    )
    engine = build_engine(tmp_path, library, FakeEmbeddingBackend())

    result = engine.analyze(image_bytes((253, 8, 0)))

    assert result.best_candidate is not None
    assert result.best_candidate.match_level == "confirmed"
    assert result.best_candidate.contrast_margin is not None
    assert result.best_candidate.contrast_margin > 0.20


def test_hard_negative_closer_returns_not_self(tmp_path) -> None:
    _write_positive_pair(tmp_path)
    write_image(tmp_path / "images" / "hard.png", (0, 255, 0))
    library = write_manifest(
        tmp_path,
        [
            sample_entry("positive-1.png", "positive", "positive-1-source"),
            sample_entry("positive-2.png", "positive", "positive-2-source"),
            sample_entry("hard.png", "hard_negative", "hard-source", tier="hard-negative"),
        ],
    )
    engine = build_engine(tmp_path, library, FakeEmbeddingBackend())

    result = engine.analyze(image_bytes((5, 250, 0)))

    assert result.best_candidate is not None
    assert result.best_candidate.match_level == "not_self"
    assert result.best_candidate.is_self is False


def test_vlm_can_lift_gray_zone_only_to_likely(tmp_path) -> None:
    _write_positive_pair(tmp_path)
    library = write_manifest(
        tmp_path,
        [
            sample_entry("positive-1.png", "positive", "positive-1-source"),
            sample_entry("positive-2.png", "positive", "positive-2-source"),
        ],
    )
    engine = build_engine(tmp_path, library, FakeEmbeddingBackend())
    analysis = engine.analyze(image_bytes((253, 8, 0)))

    reviewed = engine.apply_vlm_review(
        analysis,
        {
            "match_level": "confirmed",
            "component_scores": {
                "hair_accessory": {"score": 0.95, "visible": True},
                "eyes": {"score": 0.90, "visible": True},
                "clothing": {"score": 0.85, "visible": True},
            },
            "reason": "visible anchors agree",
        },
    )

    assert reviewed.best_candidate is not None
    assert reviewed.best_candidate.match_level == "likely"
    assert reviewed.best_candidate.is_self is True
    assert reviewed.best_candidate.requires_vlm_review is False


def test_visible_component_conflict_rejects_gray_zone(tmp_path) -> None:
    _write_positive_pair(tmp_path)
    library = write_manifest(
        tmp_path,
        [
            sample_entry("positive-1.png", "positive", "positive-1-source"),
            sample_entry("positive-2.png", "positive", "positive-2-source"),
        ],
    )
    engine = build_engine(tmp_path, library, FakeEmbeddingBackend())
    analysis = engine.analyze(image_bytes((253, 8, 0)))

    reviewed = engine.apply_vlm_review(
        analysis,
        {
            "match_level": "likely",
            "component_scores": {
                "hair_accessory": {"score": 0.20, "visible": True},
                "eyes": {"score": 0.95, "visible": True},
                "clothing": {"score": 0.85, "visible": True},
            },
        },
    )

    assert reviewed.best_candidate is not None
    assert reviewed.best_candidate.match_level == "unlikely"
    assert reviewed.best_candidate.is_self is False


class _FailingDetector:
    name = "failing"

    def detect(self, _image):
        raise AssertionError("exact-hash path should not run detection")


def _write_positive_pair(root) -> None:
    write_image(root / "images" / "positive-1.png", (255, 0, 0))
    write_image(root / "images" / "positive-2.png", (250, 20, 0))
