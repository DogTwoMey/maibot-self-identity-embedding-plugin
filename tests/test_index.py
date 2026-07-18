from __future__ import annotations

from identity_embedding.index import IndexBuilder, IndexStore

from .helpers import FakeEmbeddingBackend, sample_entry, write_image, write_manifest


def test_incremental_index_reuses_unchanged_sample(tmp_path) -> None:
    first_path = tmp_path / "images" / "first.png"
    second_path = tmp_path / "images" / "second.png"
    write_image(first_path, (255, 0, 0))
    write_image(second_path, (250, 20, 0))
    samples = [
        sample_entry("first.png", "positive", "first-source"),
        sample_entry("second.png", "positive", "second-source"),
    ]
    library = write_manifest(tmp_path, samples)
    backend = FakeEmbeddingBackend()
    builder = IndexBuilder(backend, IndexStore(tmp_path / "cache"), batch_size=8)

    first_index = builder.build(library)
    assert first_index.build_stats == {"reused": 0, "embedded": 2, "cache_hit": False}
    assert backend.extract_calls == [2]

    write_image(second_path, (245, 35, 0))
    changed_library = write_manifest(tmp_path, samples)
    second_index = builder.build(changed_library)

    assert second_index.build_stats == {"reused": 1, "embedded": 1, "cache_hit": False}
    assert backend.extract_calls == [2, 1]
