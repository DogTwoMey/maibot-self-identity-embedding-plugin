import logging
from asyncio import run
from types import SimpleNamespace

from maibot_identity_adapter import pack_bridge
from maibot_identity_adapter.plugin import IdentityEmbeddingPluginConfig, SelfIdentityEmbeddingPlugin


def test_pack_plugin_lifecycle_without_http(monkeypatch):
    state = {"closed": 0}

    def close():
        state["closed"] += 1

    library = SimpleNamespace(
        status=lambda: {"identity": {"name": "persona"}},
        identify=lambda _: {"is_self": True},
        search=lambda q: {"query": q},
        close=close,
    )
    monkeypatch.setattr(pack_bridge.PersonaLibrary, "open", lambda *a, **kw: library)
    plugin = SelfIdentityEmbeddingPlugin()
    plugin._ctx = SimpleNamespace(logger=logging.getLogger("test"))
    plugin._plugin_config_instance = IdentityEmbeddingPluginConfig.model_validate(
        {"plugin": {"enabled": True}, "studio": {"mode": "pack", "enable_memory_search": True}}
    )

    async def check():
        await plugin.on_load()
        assert (await plugin.api_status())["mode"] == "pack"
        assert plugin._bridge.identify(b"test")["is_self"]
        assert (await plugin.handle_search_persona_memory("term"))["query"] == "term"
        plugin._plugin_config_instance.plugin.enabled = False
        await plugin.on_config_update("self", {}, "1")
        assert state["closed"] == 1
        assert not (await plugin.handle_search_persona_memory("term"))["success"]
        await plugin.on_unload()
        assert state["closed"] == 1

    run(check())
