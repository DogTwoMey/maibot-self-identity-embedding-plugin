"""MaiBot 到本地身份工作台的 HTTP 桥接。"""

from base64 import b64encode
from json import dumps, loads
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class StudioBridge:
    """复用工作台已审核的视觉参考与资料记忆。"""

    def __init__(self, base_url: str, token: str, timeout: float = 120):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError("身份工作台必须使用本机 HTTP 地址")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("工作台地址格式无效")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def request(self, path: str, payload: dict | None = None) -> dict:
        """调用工作台并显式传播错误。"""
        content = dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(
            self.base_url + "/api/" + path,
            data=content,
            headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return loads(response.read(4 * 1024 * 1024))
        except HTTPError as exc:
            raise RuntimeError(
                f"工作台请求失败 HTTP {exc.code}: {exc.read(4096).decode('utf-8', errors='replace')}"
            ) from exc
        except URLError as exc:
            raise RuntimeError(f"无法连接身份工作台：{exc.reason}") from exc

    def identify(self, image: bytes) -> dict:
        """提交当前消息图片，获取逐人物识别证据。"""
        return self.request("identify", {"image_base64": b64encode(image).decode("ascii")})

    def search(self, query: str) -> dict:
        """检索工作台内的资料记忆。"""
        return self.request("search", {"query": query})
