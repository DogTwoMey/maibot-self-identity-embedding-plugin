from __future__ import annotations

from base64 import b64encode
from io import BytesIO

from PIL import Image

from maibot_identity_adapter.image_input import extract_image_from_message


def test_extracts_direct_binary_without_host_database() -> None:
    buffer = BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(buffer, format="PNG")
    image_bytes = buffer.getvalue()
    message = {
        "message_id": "m1",
        "raw_message": [{"type": "image", "binary_data_base64": b64encode(image_bytes).decode("ascii")}],
    }

    extracted, debug = extract_image_from_message(message, 1024 * 1024)

    assert extracted == image_bytes
    assert debug["message_id"] == "m1"
