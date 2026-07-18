"""Dependency-isolated CCIP worker using a JSON-lines protocol on stdio."""

from __future__ import annotations

import json
import sys
import traceback
from base64 import b64decode
from importlib.metadata import version
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageOps

PROTOCOL_VERSION = 1
PROTOCOL_STDOUT = sys.stdout


def main() -> int:
    sys.stdout = sys.stderr
    _send({"event": "ready", "protocol": PROTOCOL_VERSION})
    for line in sys.stdin:
        normalized = line.strip()
        if not normalized:
            continue
        request_id = ""
        try:
            request = json.loads(normalized)
            request_id = str(request.get("id") or "")
            result = _dispatch(request)
            _send({"id": request_id, "ok": True, "result": result})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _send(
                {
                    "id": request_id,
                    "ok": False,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
    return 0


def _dispatch(request: dict[str, Any]) -> dict[str, Any]:
    method = str(request.get("method") or "")
    model = str(request.get("model") or "ccip-caformer-24-randaug-pruned")
    image_size = int(request.get("image_size") or 384)
    if method == "health":
        return {
            "protocol": PROTOCOL_VERSION,
            "python": sys.version.split()[0],
            "dghs_imgutils": version("dghs-imgutils"),
            "numpy": np.__version__,
            "model": model,
            "image_size": image_size,
        }
    if method == "extract_features":
        from imgutils.metrics import ccip_batch_extract_features

        images = _decode_images(request)
        features = ccip_batch_extract_features(images, size=image_size, model=model)
        return {"features": np.asarray(features, dtype=np.float32).tolist()}
    if method == "pairwise_distances":
        from imgutils.metrics import ccip_batch_differences

        features = np.asarray(request.get("features"), dtype=np.float32)
        if features.ndim != 2 or not len(features):
            raise ValueError(f"特征矩阵维度异常：{features.shape}")
        distances = ccip_batch_differences([row for row in features], model=model)
        return {"distances": np.asarray(distances, dtype=np.float32).tolist()}
    if method == "default_threshold":
        from imgutils.metrics import ccip_default_threshold

        return {"threshold": float(ccip_default_threshold(model))}
    if method == "detect":
        images = _decode_images(request)
        if len(images) != 1:
            raise ValueError("detect 每次只接受一张图片。")
        return {"detections": _detect(images[0], request)}
    raise ValueError(f"未知 worker method：{method}")


def _detect(image: Image.Image, request: dict[str, Any]) -> list[dict[str, Any]]:
    from imgutils.detect import detect_heads, detect_person

    mode = str(request.get("mode") or "auto").lower()
    confidence_threshold = float(request.get("confidence_threshold") or 0.35)
    iou_threshold = float(request.get("iou_threshold") or 0.60)
    detections = []
    if mode in {"auto", "person"}:
        detections = detect_person(
            image,
            level=str(request.get("person_level") or "m"),
            conf_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
        )
    if not detections and mode in {"auto", "head"}:
        detections = detect_heads(
            image,
            model_name=str(request.get("head_model") or "head_detect_v2.0_s"),
            conf_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
        )
    return [
        {
            "bbox": [int(value) for value in bbox],
            "kind": str(kind),
            "confidence": float(confidence),
        }
        for bbox, kind, confidence in detections
    ]


def _decode_images(request: dict[str, Any]) -> list[Image.Image]:
    encoded_images = request.get("images")
    if not isinstance(encoded_images, list) or not encoded_images:
        raise ValueError("请求缺少 images。")
    images: list[Image.Image] = []
    for encoded in encoded_images:
        image_bytes = b64decode(str(encoded), validate=True)
        with Image.open(BytesIO(image_bytes)) as source:
            images.append(ImageOps.exif_transpose(source).convert("RGB").copy())
    return images


def _send(payload: dict[str, Any]) -> None:
    PROTOCOL_STDOUT.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    PROTOCOL_STDOUT.flush()


if __name__ == "__main__":
    raise SystemExit(main())
