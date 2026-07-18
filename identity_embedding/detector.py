"""Anime-character detection and single-character cropping."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from .models import CharacterCandidate
from .worker_client import CcipWorkerClient


class CharacterDetector(Protocol):
    """Detector interface used by the engine."""

    @property
    def name(self) -> str: ...

    def detect(self, image: Image.Image) -> list[CharacterCandidate]: ...


class WholeImageDetector:
    """No-model detector for controlled single-character inputs and tests."""

    @property
    def name(self) -> str:
        return "whole_image"

    def detect(self, image: Image.Image) -> list[CharacterCandidate]:
        return [
            CharacterCandidate(
                index=1,
                bbox=(0, 0, image.width, image.height),
                detection_kind="whole_image",
                detection_confidence=1.0,
                image=image.copy(),
            )
        ]


@dataclass(frozen=True)
class DetectorConfig:
    mode: str = "auto"
    person_level: str = "m"
    head_model: str = "head_detect_v2.0_s"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.6
    crop_margin: float = 0.12
    max_candidates: int = 4
    fallback_whole_image: bool = True


class WorkerCharacterDetector:
    """Person-first detector implemented by the isolated CCIP worker."""

    def __init__(self, config: DetectorConfig, client: CcipWorkerClient) -> None:
        normalized_mode = config.mode.strip().lower()
        if normalized_mode not in {"auto", "person", "head", "whole"}:
            raise ValueError(f"不支持的检测模式：{config.mode}")
        self.config = DetectorConfig(**{**config.__dict__, "mode": normalized_mode})
        self.client = client

    @property
    def name(self) -> str:
        return f"imgutils:{self.config.mode}"

    def detect(self, image: Image.Image) -> list[CharacterCandidate]:
        if self.config.mode == "whole":
            return WholeImageDetector().detect(image)

        response = self.client.request_images(
            "detect",
            [image],
            extra={
                "mode": self.config.mode,
                "person_level": self.config.person_level,
                "head_model": self.config.head_model,
                "confidence_threshold": self.config.confidence_threshold,
                "iou_threshold": self.config.iou_threshold,
            },
        )
        detections = [
            (tuple(item["bbox"]), str(item["kind"]), float(item["confidence"]))
            for item in response.get("detections", [])
        ]

        candidates = self._build_candidates(image, detections)
        if candidates:
            return candidates[: self.config.max_candidates]
        if self.config.fallback_whole_image:
            return WholeImageDetector().detect(image)
        return []

    def _build_candidates(
        self,
        image: Image.Image,
        detections: Sequence[tuple[tuple[int, int, int, int], str, float]],
    ) -> list[CharacterCandidate]:
        ranked = sorted(
            detections,
            key=lambda item: float(item[2]) * max(1, (item[0][2] - item[0][0]) * (item[0][3] - item[0][1])),
            reverse=True,
        )
        candidates: list[CharacterCandidate] = []
        for index, (bbox, kind, confidence) in enumerate(ranked[: self.config.max_candidates], start=1):
            crop_bbox = _expand_bbox(
                bbox,
                image.size,
                margin=self.config.crop_margin,
                head_mode=str(kind).lower() == "head",
            )
            crop = image.crop(crop_bbox).convert("RGB")
            if min(crop.size) < 16:
                continue
            candidates.append(
                CharacterCandidate(
                    index=index,
                    bbox=crop_bbox,
                    detection_kind=str(kind),
                    detection_confidence=float(confidence),
                    image=crop,
                )
            )
        return candidates


def _expand_bbox(
    bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
    *,
    margin: float,
    head_mode: bool,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(value) for value in bbox)
    width = max(1, x1 - x0)
    height = max(1, y1 - y0)
    if head_mode:
        center_x = (x0 + x1) / 2.0
        target_width = width * 2.2
        target_height = height * 3.2
        x0 = int(center_x - target_width / 2.0)
        x1 = int(center_x + target_width / 2.0)
        y0 = int(y0 - height * 0.45)
        y1 = int(y0 + target_height)
    else:
        x0 -= int(width * margin)
        x1 += int(width * margin)
        y0 -= int(height * margin)
        y1 += int(height * margin)

    image_width, image_height = image_size
    return (
        max(0, min(x0, image_width - 1)),
        max(0, min(y0, image_height - 1)),
        max(1, min(x1, image_width)),
        max(1, min(y1, image_height)),
    )
