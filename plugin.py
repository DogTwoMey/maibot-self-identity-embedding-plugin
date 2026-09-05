"""MaiBot plugin entrypoint."""

if __package__:
    from .maibot_identity_adapter import SelfIdentityEmbeddingPlugin
else:
    from maibot_identity_adapter import SelfIdentityEmbeddingPlugin


def create_plugin() -> SelfIdentityEmbeddingPlugin:
    return SelfIdentityEmbeddingPlugin()
