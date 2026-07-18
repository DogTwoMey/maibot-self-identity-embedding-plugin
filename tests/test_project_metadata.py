from __future__ import annotations

import json
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_current_author_and_upstream_attribution_are_separate() -> None:
    manifest = json.loads((PROJECT_ROOT / "_manifest.json").read_text(encoding="utf-8"))
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as file_handle:
        project = tomllib.load(file_handle)["project"]
    license_text = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
    third_party_text = (PROJECT_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")

    assert manifest["author"]["name"] == "DogTwoMey"
    assert project["authors"] == [{"name": "DogTwoMey"}]
    assert "Copyright (c) 2026 DogTwoMey" in license_text
    assert "Copyright (c) 2026 SengokuCola" not in license_text
    assert "Copyright (c) 2026 SengokuCola" in third_party_text
