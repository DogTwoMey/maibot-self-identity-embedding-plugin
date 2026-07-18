"""Atomic NumPy/JSON index for curated identity samples."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .backend import EmbeddingBackend
from .manifest import IdentitySampleLibrary
from .models import SampleRecord

INDEX_SCHEMA_VERSION = 1


@dataclass
class EmbeddingIndex:
    """In-memory embedding index and aligned sample metadata."""

    features: np.ndarray
    samples: list[SampleRecord]
    backend_fingerprint: str
    manifest_digest: str
    build_stats: dict[str, Any]

    @property
    def positive_indices(self) -> list[int]:
        return [index for index, sample in enumerate(self.samples) if sample.role == "positive"]

    @property
    def hard_negative_indices(self) -> list[int]:
        return [index for index, sample in enumerate(self.samples) if sample.role == "hard_negative"]


class IndexStore:
    """Persists a safe, non-pickle feature matrix and JSON metadata."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir.expanduser().resolve()
        self.features_path = self.cache_dir / "features.npz"
        self.metadata_path = self.cache_dir / "metadata.json"

    def load(self, library: IdentitySampleLibrary, backend: EmbeddingBackend) -> EmbeddingIndex | None:
        raw = self.load_raw()
        if raw is None:
            return None
        metadata, features = raw
        if metadata.get("backend_fingerprint") != backend.fingerprint:
            return None
        if metadata.get("manifest_digest") != library.manifest_digest:
            return None

        cached_entries = metadata.get("samples")
        if not isinstance(cached_entries, list):
            return None
        expected_samples = library.online_samples
        expected_keys = [_sample_cache_key(sample) for sample in expected_samples]
        cached_keys = [str(item.get("cache_key") or "") for item in cached_entries if isinstance(item, dict)]
        if cached_keys != expected_keys or len(features) != len(expected_samples):
            return None
        return EmbeddingIndex(
            features=features,
            samples=expected_samples,
            backend_fingerprint=backend.fingerprint,
            manifest_digest=library.manifest_digest,
            build_stats={"reused": len(expected_samples), "embedded": 0, "cache_hit": True},
        )

    def load_raw(self) -> tuple[dict[str, Any], np.ndarray] | None:
        if not self.metadata_path.is_file() or not self.features_path.is_file():
            return None
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            with np.load(self.features_path, allow_pickle=False) as archive:
                features = np.asarray(archive["features"], dtype=np.float32)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None
        if metadata.get("schema_version") != INDEX_SCHEMA_VERSION:
            return None
        if features.ndim != 2 or not np.isfinite(features).all():
            return None
        return metadata, features

    def write(
        self,
        *,
        library: IdentitySampleLibrary,
        backend: EmbeddingBackend,
        samples: Sequence[SampleRecord],
        features: np.ndarray,
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        feature_matrix = np.asarray(features, dtype=np.float32)
        if feature_matrix.ndim != 2 or len(feature_matrix) != len(samples):
            raise ValueError("索引特征数量与样本数量不一致。")

        metadata = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "backend_fingerprint": backend.fingerprint,
            "manifest_digest": library.manifest_digest,
            "identity_id": library.identity.identity_id,
            "feature_shape": list(feature_matrix.shape),
            "samples": [{**sample.public_metadata(), "cache_key": _sample_cache_key(sample)} for sample in samples],
        }

        feature_temp_path = _new_temp_path(self.cache_dir, ".npz")
        metadata_temp_path = _new_temp_path(self.cache_dir, ".json")
        try:
            with feature_temp_path.open("wb") as file_handle:
                np.savez_compressed(file_handle, features=feature_matrix)
                file_handle.flush()
                os.fsync(file_handle.fileno())
            metadata_temp_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            feature_temp_path.replace(self.features_path)
            metadata_temp_path.replace(self.metadata_path)
        finally:
            feature_temp_path.unlink(missing_ok=True)
            metadata_temp_path.unlink(missing_ok=True)


class IndexBuilder:
    """Incrementally embeds only new or changed curated samples."""

    def __init__(self, backend: EmbeddingBackend, store: IndexStore, batch_size: int = 8) -> None:
        self.backend = backend
        self.store = store
        self.batch_size = max(1, int(batch_size))

    def load_or_build(self, library: IdentitySampleLibrary, force: bool = False) -> EmbeddingIndex:
        if not force:
            loaded = self.store.load(library, self.backend)
            if loaded is not None:
                return loaded
        return self.build(library, allow_reuse=not force)

    def build(self, library: IdentitySampleLibrary, allow_reuse: bool = True) -> EmbeddingIndex:
        samples = library.online_samples
        if not samples:
            raise ValueError("没有可进入在线索引的样本。")

        reused_features: dict[str, np.ndarray] = {}
        raw_cache = self.store.load_raw() if allow_reuse else None
        if raw_cache is not None:
            metadata, old_features = raw_cache
            cached_entries = metadata.get("samples") or []
            cache_matches_backend = metadata.get("backend_fingerprint") == self.backend.fingerprint
            if cache_matches_backend and len(cached_entries) == len(old_features):
                for entry, feature in zip(cached_entries, old_features, strict=True):
                    if isinstance(entry, dict) and entry.get("cache_key"):
                        reused_features[str(entry["cache_key"])] = np.asarray(feature, dtype=np.float32)

        aligned_features: list[np.ndarray | None] = []
        missing_positions: list[int] = []
        missing_samples: list[SampleRecord] = []
        for position, sample in enumerate(samples):
            cached_feature = reused_features.get(_sample_cache_key(sample))
            aligned_features.append(cached_feature)
            if cached_feature is None:
                missing_positions.append(position)
                missing_samples.append(sample)

        for start in range(0, len(missing_samples), self.batch_size):
            batch_samples = missing_samples[start : start + self.batch_size]
            batch_images = [_load_rgb_image(sample.path) for sample in batch_samples]
            batch_features = self.backend.extract_features(batch_images)
            if len(batch_features) != len(batch_samples):
                raise RuntimeError("嵌入后端返回的特征数量与输入图片不一致。")
            for local_index, feature in enumerate(batch_features):
                target_position = missing_positions[start + local_index]
                aligned_features[target_position] = np.asarray(feature, dtype=np.float32)

        if any(feature is None for feature in aligned_features):
            raise RuntimeError("索引构建后仍存在缺失特征。")
        feature_matrix = np.stack([feature for feature in aligned_features if feature is not None]).astype(np.float32)
        self.store.write(
            library=library,
            backend=self.backend,
            samples=samples,
            features=feature_matrix,
        )
        stats = {
            "reused": len(samples) - len(missing_samples),
            "embedded": len(missing_samples),
            "cache_hit": False,
        }
        return EmbeddingIndex(
            features=feature_matrix,
            samples=samples,
            backend_fingerprint=self.backend.fingerprint,
            manifest_digest=library.manifest_digest,
            build_stats=stats,
        )


def _sample_cache_key(sample: SampleRecord) -> str:
    return f"{sample.file}:{sample.sha256}"


def _load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB").copy()


def _new_temp_path(directory: Path, suffix: str) -> Path:
    with NamedTemporaryFile(prefix="identity-index-", suffix=suffix, dir=directory, delete=False) as file_handle:
        return Path(file_handle.name)
