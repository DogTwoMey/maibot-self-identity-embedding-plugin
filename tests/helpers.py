"""Test fixtures that avoid loading real CCIP models."""

from __future__ import annotations

import json
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from identity_embedding.detector import WholeImageDetector
from identity_embedding.engine import GateConfig, IdentityEngine
from identity_embedding.index import IndexBuilder, IndexStore
from identity_embedding.manifest import IdentitySampleLibrary


class FakeEmbeddingBackend:
    """Deterministic RGB unit-vector embedding used by gate tests."""

    name = "fake"
    fingerprint = "fake-rgb-v1"

    def __init__(self, threshold: float = 0.16, *, fail_on_use: bool = False) -> None:
        self.threshold = threshold
        self.fail_on_use = fail_on_use
        self.extract_calls: list[int] = []

    def extract_features(self, images: Sequence[Image.Image]) -> np.ndarray:
        if self.fail_on_use:
            raise AssertionError("exact-hash path should not use the embedding backend")
        self.extract_calls.append(len(images))
        features = []
        for image in images:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
            features.append(rgb / max(float(np.linalg.norm(rgb)), 1e-12))
        return np.asarray(features, dtype=np.float32)

    def pairwise_distances(self, features: np.ndarray) -> np.ndarray:
        if self.fail_on_use:
            raise AssertionError("exact-hash path should not use the embedding backend")
        normalized = np.asarray(features, dtype=np.float32)
        return np.linalg.norm(normalized[:, None, :] - normalized[None, :, :], axis=2).astype(np.float32)

    def default_threshold(self) -> float:
        if self.fail_on_use:
            raise AssertionError("exact-hash path should not use the embedding backend")
        return self.threshold


def write_image(path: Path, color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (32, 32), color)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path.read_bytes()


def image_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, format="PNG")
    return buffer.getvalue()


def write_manifest(root: Path, samples: list[dict[str, Any]]) -> IdentitySampleLibrary:
    manifest_path = root / "samples.json"
    manifest_path.write_text(
        json.dumps(
            {
                "identity": {
                    "id": "dracaene-sunbringer",
                    "name": "德蕾琪娜·挽昼",
                    "aliases": ["小挽昼"],
                },
                "samples": samples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return IdentitySampleLibrary.load(manifest_path, root / "images")


def sample_entry(
    file_name: str,
    role: str,
    source_group: str,
    *,
    tier: str = "canonical",
) -> dict[str, Any]:
    return {
        "file": file_name,
        "role": role,
        "tier": tier,
        "weight": 1.0,
        "source_group": source_group,
        "description": f"test {role}",
        "source_url": "",
    }


def build_engine(
    root: Path,
    library: IdentitySampleLibrary,
    backend: FakeEmbeddingBackend,
    *,
    allow_confirm_without_hard_negatives: bool = False,
) -> IdentityEngine:
    return IdentityEngine(
        library=library,
        backend=backend,
        detector=WholeImageDetector(),
        index_builder=IndexBuilder(backend, IndexStore(root / "cache"), batch_size=2),
        gate=GateConfig(
            positive_threshold=backend.threshold,
            possible_threshold_multiplier=1.5,
            reject_threshold_multiplier=3.0,
            min_contrast_margin=0.20,
            hard_negative_override_margin=0.02,
            min_positive_support=2,
            prototype_weight=0.25,
            allow_confirm_without_hard_negatives=allow_confirm_without_hard_negatives,
        ),
    )
