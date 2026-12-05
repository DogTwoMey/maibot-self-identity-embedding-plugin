from __future__ import annotations

from asyncio import run
from base64 import b64encode
from io import BytesIO
from json import loads
from pathlib import Path
from tomllib import load
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image

from maibot_identity_adapter.core_loader import ensure_core_importable
from maibot_identity_adapter.plugin import (
    IdentityEmbeddingPluginConfig,
    _best_candidate,
    _bridge_evidence_content,
    _distance_similarity,
    _extract_message,
    build_som_review_crops,
)
from plugin import create_plugin

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), (80, 110, 140)).save(buf, format="PNG")
    return buf.getvalue()


def test_adapter_metadata_and_core_submodule_contract() -> None:
    manifest = loads((PROJECT_ROOT / "_manifest.json").read_text(encoding="utf-8"))
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as file_handle:
        project = load(file_handle)["project"]
    modules = (PROJECT_ROOT / ".gitmodules").read_text(encoding="utf-8")

    assert manifest["author"]["name"] == "MeyLin"
    assert manifest["license"] == "MPL-2.0"
    assert manifest["host_application"]["max_version"] == "1.99.99"
    assert "i18n" not in manifest
    assert project["authors"] == [{"name": "MeyLin"}]
    assert project["license"] == "MPL-2.0"
    assert "DogTwoMey/multimodal-persona-identity.git" in modules
    assert ensure_core_importable() == (PROJECT_ROOT / "core").resolve()


def test_entrypoint_uses_adapter_plugin() -> None:
    plugin = create_plugin()

    assert type(plugin).__name__ == "SelfIdentityEmbeddingPlugin"
    assert plugin.config_model().studio.base_url == "http://127.0.0.1:8799"


def test_payload_helpers_keep_host_translation_local() -> None:
    message = {"result": {"data": {"message": {"message_id": "m1", "raw_message": []}}}}
    payload = {
        "best_candidate_index": 2,
        "candidates": [{"index": 1}, {"index": 2, "match_level": "likely"}],
    }

    assert _extract_message(message)["message_id"] == "m1"
    assert _extract_message(message["result"]["data"]["message"])["message_id"] == "m1"
    assert _best_candidate(payload)["match_level"] == "likely"
    assert _distance_similarity(0.25) == 0.75


def test_message_lookup_requests_host_binary_payload() -> None:
    plugin = create_plugin()
    content = _png_bytes()
    capability = AsyncMock(
        return_value={
            "message_id": "m1",
            "raw_message": [
                {
                    "type": "image",
                    "binary_data_base64": b64encode(content).decode("ascii"),
                }
            ],
        }
    )
    plugin._ctx = SimpleNamespace(call_capability=capability)
    plugin._plugin_config_instance = IdentityEmbeddingPluginConfig()
    result, debug = run(plugin._resolve_image("", "m1", "existing-session"))
    assert result == content
    assert debug["source"] == "message"
    capability.assert_awaited_once_with(
        "message.get_by_id",
        message_id="m1",
        chat_id="existing-session",
        include_binary_data=True,
    )


def test_planner_content_preserves_bbox_and_multi_person_evidence() -> None:
    payload = {
        "identity": {"name": "persona"},
        "match_level": "uncertain",
        "is_self": False,
        "requires_review": True,
        "bbox": [4, 6, 40, 56],
        "detection_kind": "person",
        "candidates": [{"index": 0, "bbox": [4, 6, 40, 56], "detection_kind": "person", "match_level": "uncertain"}],
    }
    content = loads(_bridge_evidence_content(payload))
    assert content["match_level"] == "uncertain"
    assert content["requires_review"] is True
    assert content["bbox"] == [4, 6, 40, 56]
    assert content["candidates"][0]["bbox"] == [4, 6, 40, 56]
    assert content["candidates"][0]["detection_kind"] == "person"
    assert content["identity"]["name"] == "persona"


def test_som_gray_zone_review_and_observation_envelope() -> None:
    raw = _png_bytes()
    som_pair = build_som_review_crops(raw, [8, 8, 48, 56])
    assert som_pair is not None

    plugin = create_plugin()
    plugin._plugin_config_instance = IdentityEmbeddingPluginConfig.model_validate(
        {"plugin": {"enabled": True}, "studio": {"mode": "pack"}, "review": {"enabled": True}}
    )
    llm_generate = AsyncMock(
        return_value={
            "success": True,
            "response": '{"match_level":"likely","confidence":0.82,"component_scores":{},"reason":"发饰与领口一致"}',
            "model": "vlm-test",
        }
    )
    plugin._ctx = SimpleNamespace(
        llm=SimpleNamespace(generate=llm_generate),
        call_capability=AsyncMock(
            return_value={
                "message_id": "m2",
                "raw_message": [{"type": "image", "binary_data_base64": b64encode(raw).decode("ascii")}],
            }
        ),
    )
    plugin._bridge = SimpleNamespace(
        identify=lambda _: {
            "success": True,
            "identity": {"id": "dracaene", "name": "德蕾琪娜"},
            "match_level": "uncertain",
            "is_self": False,
            "requires_review": True,
            "positive_distance": 0.14,
            "hard_negative_distance": 0.28,
            "contrast_margin": 0.14,
            "bbox": [8, 8, 48, 56],
            "policy": {"threshold": 0.12},
            "candidates": [{"index": 0, "bbox": [8, 8, 48, 56], "match_level": "uncertain"}],
        }
    )
    res = run(plugin._identify("", "m2", "chat-1", "这是一张挽昼图"))
    assert res["match_level"] == "likely"
    assert res["requires_review"] is False
    # 确保 context_hint 未拼入灰区视觉复核 prompt（防 MIRAGE）
    sent_prompt = llm_generate.await_args.kwargs["prompt"][0]["content"][0]["text"]
    assert "这是一张挽昼图" not in sent_prompt
    obs_res = run(plugin.api_get_observation("chat-1", "m2"))
    assert obs_res["found"] is True
    assert obs_res["observation"]["schema"] == "turn_observation.v1"


def test_memory_evidence_respects_toggle_and_formats_results() -> None:
    plugin = create_plugin()
    plugin._plugin_config_instance = IdentityEmbeddingPluginConfig.model_validate({"plugin": {"enabled": True}})
    plugin._bridge = SimpleNamespace(
        search=lambda query: {
            "results": [{"text": "verified background", "source_uri": "https://example.org/source"}],
        }
    )
    disabled = run(plugin.handle_search_persona_memory("background"))
    assert disabled["success"] is False

    plugin._plugin_config_instance.studio.enable_memory_search = True
    result = run(plugin.handle_search_persona_memory("background"))
    content = loads(result["content"])
    assert content["evidence"][0]["text"] == "verified background"
    assert content["evidence"][0]["source_uri"] == "https://example.org/source"
