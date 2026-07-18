"""MaiBot plugin entrypoint."""

from maibot_identity_adapter import SelfIdentityEmbeddingPlugin


def create_plugin() -> SelfIdentityEmbeddingPlugin:
    return SelfIdentityEmbeddingPlugin()
