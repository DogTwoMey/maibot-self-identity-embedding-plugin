from importlib.util import module_from_spec, spec_from_file_location  # noqa: I001
from pathlib import Path
import sys

from maibot_identity_adapter.plugin import PluginSectionConfig


def test_entrypoint_loads_with_maibot_package_layout(monkeypatch) -> None:
    plugin_root = Path(__file__).resolve().parents[1]
    module_name = "_maibot_plugin_test_self_identity"
    spec = spec_from_file_location(
        module_name,
        plugin_root / "plugin.py",
        submodule_search_locations=[str(plugin_root)],
    )
    assert spec is not None
    assert spec.loader is not None

    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.syspath_prepend(str(plugin_root.parent))
    spec.loader.exec_module(module)

    assert module.create_plugin().__class__.__name__ == "SelfIdentityEmbeddingPlugin"


def test_plugin_is_disabled_until_private_samples_are_configured() -> None:
    assert PluginSectionConfig().enabled is False
