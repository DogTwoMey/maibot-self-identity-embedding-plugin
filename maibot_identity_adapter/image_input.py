"""MaiBot message binary and reference image extraction via SDK payload."""

from __future__ import annotations

import re
from collections.abc import Iterable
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
    return None, debug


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
