"""Validate and expose the pinned core submodule to Python imports."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_core_importable() -> Path:
    core_root = Path(__file__).resolve().parent.parent / "core"
    package_marker = core_root / "persona_identity" / "__init__.py"
    if not package_marker.is_file():
        raise RuntimeError(
            "核心 submodule 未初始化。请执行：git submodule update --init --recursive，"
            "然后运行 scripts/bootstrap_worker.ps1。"
        )
    normalized = str(core_root)
    if normalized not in sys.path:
        sys.path.insert(0, normalized)
    return core_root
