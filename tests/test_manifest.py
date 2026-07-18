from __future__ import annotations

from hashlib import sha256

import pytest

from identity_embedding.manifest import ManifestError

from .helpers import sample_entry, write_image, write_manifest


def test_rejects_source_group_leakage(tmp_path) -> None:
    write_image(tmp_path / "images" / "online.png", (255, 0, 0))
    write_image(tmp_path / "images" / "evaluation.png", (254, 1, 0))

    with pytest.raises(ManifestError, match="source_group"):
        write_manifest(
            tmp_path,
            [
                sample_entry("online.png", "positive", "same-source"),
                sample_entry("evaluation.png", "evaluation_positive", "same-source"),
            ],
        )


def test_exact_lookup_excludes_evaluation_samples(tmp_path) -> None:
    write_image(tmp_path / "images" / "online.png", (255, 0, 0))
    evaluation_bytes = write_image(tmp_path / "images" / "evaluation.png", (250, 5, 0))
    library = write_manifest(
        tmp_path,
        [
            sample_entry("online.png", "positive", "online-source"),
            sample_entry("evaluation.png", "evaluation_positive", "held-out-source"),
        ],
    )

    assert library.find_exact_online(sha256(evaluation_bytes).hexdigest()) is None
    assert len(library.online_samples) == 1
    assert len(library.evaluation_samples) == 1
