from __future__ import annotations

from asyncio import run
from base64 import b64encode
from json import loads
from pathlib import Path
from tomllib import load
from types import SimpleNamespace
from unittest.mock import AsyncMock

from maibot_identity_adapter.core_loader import ensure_core_importable
from maibot_identity_adapter.plugin import (
    IdentityEmbeddingPluginConfig,
    _best_candidate,
    _bridge_evidence_content,
    _distance_similarity,
    _extract_message,
)
from plugin import create_plugin

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_adapter_metadata_and_core_submodule_contract() -> None:
    manifest = loads((PROJECT_ROOT / "_manifest.json").read_text(encoding="utf-8"))
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as file_handle:
        project = load(file_handle)["project"]
    modules = (PROJECT_ROOT / ".gitmodules").read_text(encoding="utf-8")

    assert manifest["author"]["name"] == "MeyLin"
    assert manifest["license"] == "MPL-2.0"
    assert project["authors"] == [{"name": "MeyLin"}]
    assert project["license"] == "MPL-2.0"
    assert "DogTwoMey/multimodal-persona-identity.git" in modules
    assert ensure_core_importable() == (PROJECT_ROOT / "core").resolve()


def test_entrypoint_uses_adapter_plugin() -> None:
    plugin = create_plugin()

    assert type(plugin).__name__ == "SelfIdentityEmbeddingPlugin"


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
    content = b"image-payload"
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


def test_planner_content_preserves_uncertain_and_multi_person_evidence():
    payload = {
        "identity": {"name": "persona"},
        "match_level": "uncertain",
        "is_self": False,
        "requires_review": True,
        "candidates": [{"index": 0, "match_level": "uncertain"}],
    }
    content = loads(_bridge_evidence_content(payload))
    assert content["match_level"] == "uncertain"
    assert content["requires_review"] is True
    assert content["candidates"][0]["index"] == 0
    assert content["identity"]["name"] == "persona"


def test_memory_evidence_is_visible_to_planner():
    plugin = create_plugin()
    plugin._plugin_config_instance = IdentityEmbeddingPluginConfig.model_validate({"plugin": {"enabled": True}})
    plugin._bridge = SimpleNamespace(
        search=lambda query: {
            "results": [{"text": "verified background", "source_uri": "https://example.org/source"}],
        }
    )
    result = run(plugin.handle_search_persona_memory("background"))
    content = loads(result["content"])
    assert content["evidence"][0]["text"] == "verified background"
    assert content["evidence"][0]["source_uri"] == "https://example.org/source"
