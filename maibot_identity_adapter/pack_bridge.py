"""MaiBot 到单角色资料包 SDK 的进程内桥接。"""

from pathlib import Path

from persona_identity import PersonaLibrary


class PackBridge:
    def __init__(self, pack: Path, config: Path):
        self.library = PersonaLibrary.open(pack, config=config)

    def request(self, path: str) -> dict:
        """提供 adapter 共用的状态接口。"""
        if path != "status":
            raise ValueError("资料包仅提供 status 管理接口")
        return self.library.status()

    def identify(self, image: bytes) -> dict:
        return self.library.identify(image)

    def search(self, query: str) -> dict:
        return self.library.search(query)

    def close(self):
        self.library.close()
