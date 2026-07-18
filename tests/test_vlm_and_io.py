from __future__ import annotations

from base64 import b64encode

import pytest

from identity_embedding.image_io import ImageInputError, read_image_reference
from identity_embedding.vlm import parse_review_response

from .helpers import image_bytes


def test_vlm_parser_accepts_fenced_json() -> None:
    result = parse_review_response(
        'prefix\n```json\n{"match_level":"likely","component_scores":{},"reason":"ok"}\n```\nsuffix'
    )

    assert result["match_level"] == "likely"
    assert result["reason"] == "ok"


def test_image_io_accepts_data_url_and_enforces_size() -> None:
    encoded = b64encode(image_bytes((255, 0, 0))).decode("ascii")

    result = read_image_reference(f"data:image/png;base64,{encoded}", max_bytes=10_000)
    assert result.startswith(b"\x89PNG")

    with pytest.raises(ImageInputError, match="超过"):
        read_image_reference(f"data:image/png;base64,{encoded}", max_bytes=10)


def test_image_io_reports_invalid_base64() -> None:
    with pytest.raises(ImageInputError, match="解码失败"):
        read_image_reference("data:image/png;base64,not-valid-%%%", max_bytes=10_000)
