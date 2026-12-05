import json
import logging
from asyncio import run
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from maibot_identity_adapter.plugin import IdentityEmbeddingPluginConfig, SelfIdentityEmbeddingPlugin
from maibot_identity_adapter.studio_bridge import StudioBridge


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._respond({"identity": {"name": "test"}})

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer test-token":
            self.send_error(403)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._respond({"success": True, "received": payload})

    def _respond(self, body):
        encoded = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args):
        pass


@pytest.fixture
def service():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join()


def test_bridge_auth_and_serialization(service):
    bridge = StudioBridge(service, "test-token")
    assert bridge.identify(b"image")["received"]["image_base64"] == "aW1hZ2U="
    assert bridge.search("term")["received"] == {"query": "term"}
    with pytest.raises(RuntimeError, match="403"):
        StudioBridge(service, "wrong").identify(b"image")


def test_bridge_rejects_external_endpoint():
    with pytest.raises(ValueError):
        StudioBridge("https://example.com", "token")


def test_plugin_studio_lifecycle_and_disabled_state(tmp_path, service):
    token = tmp_path / "token.txt"
    token.write_text("test-token")
    plugin = SelfIdentityEmbeddingPlugin()
    plugin._ctx = SimpleNamespace(logger=logging.getLogger("test"))
    plugin._plugin_config_instance = IdentityEmbeddingPluginConfig.model_validate(
        {
            "plugin": {"enabled": True},
            "studio": {
                "mode": "studio",
                "base_url": service,
                "token_file": str(token),
                "enable_memory_search": True,
            },
        }
    )

    async def check():
        await plugin.on_load()
        assert (await plugin.api_status())["mode"] == "studio"
        assert (await plugin.handle_search_persona_memory("term"))["received"]["query"] == "term"
        plugin._plugin_config_instance.plugin.enabled = False
        await plugin.on_config_update("self", {}, "1")
        assert not (await plugin.handle_search_persona_memory("term"))["success"]
        await plugin.on_unload()

    run(check())
