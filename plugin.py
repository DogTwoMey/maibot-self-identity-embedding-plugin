"""MaiBot plugin entrypoint."""

from identity_embedding.maibot_adapter import SelfIdentityEmbeddingPlugin


def create_plugin() -> SelfIdentityEmbeddingPlugin:
    return SelfIdentityEmbeddingPlugin()
