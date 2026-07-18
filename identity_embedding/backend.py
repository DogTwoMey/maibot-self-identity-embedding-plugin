"""Embedding backend interfaces and the isolated CCIP worker adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from PIL import Image

from .worker_client import CcipWorkerClient


class EmbeddingBackend(Protocol):
    """Minimal interface required by the index and gate."""

    @property
    def name(self) -> str: ...

    @property
    def fingerprint(self) -> str: ...

    def extract_features(self, images: Sequence[Image.Image]) -> np.ndarray: ...

    def pairwise_distances(self, features: np.ndarray) -> np.ndarray: ...

    def default_threshold(self) -> float: ...


class CcipEmbeddingBackend:
    """CCIP backend whose incompatible dependencies live in a child process."""

    def __init__(self, client: CcipWorkerClient) -> None:
        self.client = client
        self._default_threshold: float | None = None

    @property
    def name(self) -> str:
        return "ccip"

    @property
    def fingerprint(self) -> str:
        return self.client.fingerprint

    def extract_features(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            raise ValueError("CCIP 至少需要一张图片。")
        response = self.client.request_images("extract_features", images)
        features = response.get("features")
        return _validate_feature_matrix(features)

    def pairwise_distances(self, features: np.ndarray) -> np.ndarray:
        normalized_features = _validate_feature_matrix(features)
        response = self.client.request(
            "pairwise_distances",
            {"features": normalized_features.tolist()},
        )
        distances = response.get("distances")
        matrix = np.asarray(distances, dtype=np.float32)
        expected_shape = (len(normalized_features), len(normalized_features))
        if matrix.shape != expected_shape:
            raise RuntimeError(f"CCIP 距离矩阵维度异常：{matrix.shape} != {expected_shape}")
        return matrix

    def default_threshold(self) -> float:
        if self._default_threshold is None:
            response = self.client.request("default_threshold")
            self._default_threshold = float(response["threshold"])
        return self._default_threshold


def _validate_feature_matrix(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise RuntimeError(f"嵌入特征维度异常：{matrix.shape}")
    if not np.isfinite(matrix).all():
        raise RuntimeError("嵌入特征包含 NaN 或无穷值。")
    return matrix
