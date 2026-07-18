from __future__ import annotations

import json
import tomllib
from pathlib import Path

from maibot_identity_adapter.core_loader import ensure_core_importable
from maibot_identity_adapter.plugin import _best_candidate, _distance_similarity, _extract_message
from plugin import create_plugin

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_adapter_metadata_and_core_submodule_contract() -> None:
    manifest = json.loads((PROJECT_ROOT / "_manifest.json").read_text(encoding="utf-8"))
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as file_handle:
        project = tomllib.load(file_handle)["project"]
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
    assert _best_candidate(payload)["match_level"] == "likely"
    assert _distance_similarity(0.25) == 0.75
