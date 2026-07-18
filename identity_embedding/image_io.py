"""Image input adapter shared by MaiBot and standalone callers."""

from __future__ import annotations

import re
from base64 import b64decode
from binascii import Error as BinasciiError
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen


class ImageInputError(ValueError):
    """Raised when a target image cannot be resolved safely."""


def read_image_reference(reference: str, max_bytes: int, timeout_seconds: float = 12.0) -> bytes:
    """Read path, URL, data URL or plain base64 into bounded bytes."""

    normalized = reference.strip()
    if not normalized:
        raise ImageInputError("图片引用为空。")

    data_url_match = re.fullmatch(r"data:image/[A-Za-z0-9.+-]+;base64,(.+)", normalized, re.DOTALL)
    if data_url_match is not None:
        return _decode_bounded_base64(data_url_match.group(1), max_bytes)

    if len(normalized) >= 128 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", normalized):
        try:
            return _decode_bounded_base64(normalized, max_bytes)
        except ImageInputError:
            pass

    if _is_windows_path(normalized):
        return _read_file(Path(normalized), max_bytes)

    parsed = urlparse(normalized)
    scheme = parsed.scheme.lower()
    if scheme == "file":
        file_path = Path(f"//{parsed.netloc}{unquote(parsed.path)}") if parsed.netloc else Path(unquote(parsed.path))
        return _read_file(file_path, max_bytes)
    if scheme in {"http", "https"}:
        request = Request(normalized, headers={"User-Agent": "MaiBot-self-identity-embedding/0.1"})
        with urlopen(request, timeout=timeout_seconds) as response:
            content_type = str(response.headers.get("Content-Type") or "").lower()
            if content_type and not content_type.startswith("image/"):
                raise ImageInputError(f"URL 返回的不是图片：{content_type}")
            image_bytes = response.read(max_bytes + 1)
        return _ensure_bounded(image_bytes, max_bytes)
    if scheme:
        raise ImageInputError(f"不支持的图片引用协议：{scheme}")
    return _read_file(Path(normalized), max_bytes)


def extract_image_from_message(message: dict[str, Any], max_bytes: int) -> tuple[bytes | None, dict[str, Any]]:
    """Extract the first usable image segment without depending on host internals."""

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
                return _decode_bounded_base64(direct_base64, max_bytes), debug
            except ImageInputError as exc:
                debug["attempts"].append({"component": component_index, "kind": "binary", "error": str(exc)})

        for reference in _iter_references(component):
            try:
                return read_image_reference(reference, max_bytes), debug
            except (ImageInputError, OSError) as exc:
                debug["attempts"].append({"component": component_index, "kind": "reference", "error": str(exc)[:200]})

        image_hash = _extract_image_hash(component)
        if image_hash:
            cache_bytes, cache_reason = read_maibot_cached_image(image_hash, max_bytes)
            debug["attempts"].append({"component": component_index, "kind": "maibot_cache", "result": cache_reason})
            if cache_bytes is not None:
                return cache_bytes, debug
    return None, debug


def read_maibot_cached_image(image_hash: str, max_bytes: int) -> tuple[bytes | None, str]:
    """Optional compatibility seam for hash-only MaiBot image segments."""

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
        return _read_file(Path(raw_path).expanduser().resolve(), max_bytes), "cache_file_ok"
    except (OSError, ValueError) as exc:
        return None, f"cache_read_error:{type(exc).__name__}:{exc}"


def _iter_references(component: dict[str, Any]) -> Iterable[str]:
    for key in ("data", "url", "file", "file_path", "path", "data_url"):
        yield from _flatten_reference(component.get(key))


def _flatten_reference(value: Any) -> list[str]:
    if isinstance(value, dict):
        result: list[str] = []
        for nested_key in ("base64", "data_url", "url", "file", "file_path", "path", "data"):
            result.extend(_flatten_reference(value.get(nested_key)))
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


def _decode_bounded_base64(value: str, max_bytes: int) -> bytes:
    try:
        image_bytes = b64decode("".join(value.split()), validate=True)
    except (BinasciiError, ValueError) as exc:
        raise ImageInputError("Base64 图片解码失败。") from exc
    return _ensure_bounded(image_bytes, max_bytes)


def _read_file(path: Path, max_bytes: int) -> bytes:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ImageInputError(f"图片文件不存在：{resolved}")
    if resolved.stat().st_size > max_bytes:
        raise ImageInputError(f"图片文件超过 {max_bytes} 字节限制。")
    return _ensure_bounded(resolved.read_bytes(), max_bytes)


def _ensure_bounded(image_bytes: bytes, max_bytes: int) -> bytes:
    if not image_bytes:
        raise ImageInputError("图片内容为空。")
    if len(image_bytes) > max_bytes:
        raise ImageInputError(f"图片超过 {max_bytes} 字节限制。")
    return image_bytes


def _is_windows_path(value: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[\\/]", value))
