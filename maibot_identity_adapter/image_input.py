"""MaiBot-specific message and image-cache translation."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from persona_identity.image_io import ImageInputError, read_image_reference


def extract_image_from_message(message: dict[str, Any], max_bytes: int) -> tuple[bytes | None, dict[str, Any]]:
    debug: dict[str, Any] = {
        "message_id": str(message.get("message_id") or ""),
        "raw_message_type": type(message.get("raw_message")).__name__,
        "attempts": [],
    }
    raw_message = message.get("raw_message")
    if not isinstance(raw_message, list):
        return None, debug
    for component_index, component in enumerate(raw_message):
        if not isinstance(component, dict) or str(component.get("type") or "").lower() != "image":
            continue
        direct_base64 = str(component.get("binary_data_base64") or "").strip()
        if direct_base64:
            try:
                return read_image_reference(f"data:image/unknown;base64,{direct_base64}", max_bytes), debug
            except ImageInputError as exc:
                debug["attempts"].append({"component": component_index, "kind": "binary", "error": str(exc)})
        for reference in _iter_references(component):
            try:
                return read_image_reference(reference, max_bytes), debug
            except (ImageInputError, OSError) as exc:
                debug["attempts"].append({"component": component_index, "kind": "reference", "error": str(exc)[:200]})
        image_hash = _extract_image_hash(component)
        if image_hash:
            cache_bytes, cache_reason = _read_maibot_cached_image(image_hash, max_bytes)
            debug["attempts"].append({"component": component_index, "kind": "maibot_cache", "result": cache_reason})
            if cache_bytes is not None:
                return cache_bytes, debug
    return None, debug


def _read_maibot_cached_image(image_hash: str, max_bytes: int) -> tuple[bytes | None, str]:
    try:
        from sqlmodel import select
        from src.common.database.database import get_db_session
        from src.common.database.database_model import Images, ImageType
    except ImportError as exc:
        return None, f"host_cache_api_unavailable:{type(exc).__name__}"
    try:
        with get_db_session() as db:
            statement = select(Images).filter_by(image_hash=image_hash, image_type=ImageType.IMAGE).limit(1)
            image_record = db.exec(statement).first()
            if image_record is None or image_record.no_file_flag:
                return None, "cache_record_not_found_or_no_file"
            raw_path = str(image_record.full_path or "").strip()
        if not raw_path:
            return None, "cache_record_empty_path"
        return read_image_reference(str(Path(raw_path).expanduser().resolve()), max_bytes), "cache_file_ok"
    except (ImageInputError, OSError, ValueError) as exc:
        return None, f"cache_read_error:{type(exc).__name__}:{exc}"


def _iter_references(component: dict[str, Any]) -> Iterable[str]:
    for key in ("data", "url", "file", "file_path", "path", "data_url"):
        yield from _flatten_reference(component.get(key))


def _flatten_reference(value: Any) -> list[str]:
    if isinstance(value, dict):
        result: list[str] = []
        for key in ("base64", "data_url", "url", "file", "file_path", "path", "data"):
            result.extend(_flatten_reference(value.get(key)))
        return result
    if isinstance(value, list):
        result = []
        for item in value:
            result.extend(_flatten_reference(item))
        return result
    normalized = str(value or "").strip()
    if not normalized:
        return []
    references = [normalized]
    cq_match = re.search(r"(?:url|file|path)=([^,\]]+)", normalized)
    if cq_match is not None:
        references.append(cq_match.group(1).strip())
    return references


def _extract_image_hash(component: dict[str, Any]) -> str:
    for key in ("hash", "binary_hash", "image_hash", "file_hash"):
        value = str(component.get(key) or "").strip()
        if value:
            return value
    return ""
