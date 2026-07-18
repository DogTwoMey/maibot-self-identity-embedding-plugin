"""Persistent JSON-lines client for the dependency-isolated CCIP worker."""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from base64 import b64encode
from collections import deque
from collections.abc import Sequence
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from time import monotonic
from typing import Any

from PIL import Image

WORKER_PROTOCOL_VERSION = 1


class WorkerUnavailableError(RuntimeError):
    """Raised when the isolated worker has not been installed."""


class WorkerProtocolError(RuntimeError):
    """Raised when the worker exits, times out or returns an error."""


class CcipWorkerClient:
    """Serializes inference calls through one lazily started worker process."""

    def __init__(
        self,
        *,
        python_path: Path,
        worker_script: Path,
        model_cache_dir: Path,
        model: str,
        image_size: int,
        startup_timeout_seconds: float = 30.0,
        request_timeout_seconds: float = 240.0,
    ) -> None:
        self.python_path = python_path.expanduser().resolve()
        self.worker_script = worker_script.expanduser().resolve()
        self.model_cache_dir = model_cache_dir.expanduser().resolve()
        self.model = model.strip()
        self.image_size = int(image_size)
        self.startup_timeout_seconds = max(1.0, float(startup_timeout_seconds))
        self.request_timeout_seconds = max(1.0, float(request_timeout_seconds))
        if self.image_size < 64:
            raise ValueError("CCIP image_size 不能小于 64。")

        self._request_lock = Lock()
        self._responses: Queue[dict[str, Any]] = Queue()
        self._stderr_lines: deque[str] = deque(maxlen=40)
        self._process: subprocess.Popen[str] | None = None

    @property
    def available(self) -> bool:
        return self.python_path.is_file() and self.worker_script.is_file()

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def fingerprint(self) -> str:
        lock_path = self.worker_script.parent / "uv.lock"
        lock_digest = sha256(lock_path.read_bytes()).hexdigest()[:12] if lock_path.is_file() else "unlocked"
        return f"ccip-worker:v{WORKER_PROTOCOL_VERSION}:{lock_digest}:{self.model}:{self.image_size}"

    def health(self) -> dict[str, Any]:
        return self.request("health")

    def request_images(
        self,
        method: str,
        images: Sequence[Image.Image],
        *,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = dict(extra or {})
        payload["images"] = [_encode_image(image) for image in images]
        return self.request(method, payload)

    def request(self, method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._request_lock:
            self._ensure_started()
            request_id = uuid.uuid4().hex
            request_payload = {
                "id": request_id,
                "method": method,
                "model": self.model,
                "image_size": self.image_size,
                **(payload or {}),
            }
            process = self._require_running_process()
            assert process.stdin is not None
            try:
                process.stdin.write(json.dumps(request_payload, ensure_ascii=False) + "\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self.close()
                raise WorkerProtocolError(f"CCIP worker 写入失败：{exc}{self._stderr_suffix()}") from exc

            deadline = monotonic() + self.request_timeout_seconds
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    self.close()
                    error_suffix = self._stderr_suffix()
                    raise WorkerProtocolError(
                        f"CCIP worker 调用 {method} 超时（{self.request_timeout_seconds:.1f}s）。{error_suffix}"
                    )
                response = self._wait_response(remaining)
                if response.get("id") != request_id:
                    continue
                if response.get("ok") is not True:
                    error = response.get("error") or {}
                    error_type = str(error.get("type") or "WorkerError")
                    error_message = str(error.get("message") or "未知错误")
                    raise WorkerProtocolError(f"CCIP worker {error_type}: {error_message}{self._stderr_suffix()}")
                result = response.get("result")
                if not isinstance(result, dict):
                    raise WorkerProtocolError("CCIP worker result 必须是对象。")
                return result

    def close(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3.0)

    def _ensure_started(self) -> None:
        if self.running:
            return
        self.close()
        if not self.available:
            raise WorkerUnavailableError(
                "CCIP 隔离 worker 尚未安装。请在插件目录运行 "
                "`powershell -ExecutionPolicy Bypass -File scripts/bootstrap_worker.ps1`。"
            )

        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        worker_environment = os.environ.copy()
        worker_environment.update(
            {
                "HF_HOME": str(self.model_cache_dir),
                "HF_HUB_CACHE": str(self.model_cache_dir / "hub"),
                "HUGGINGFACE_HUB_CACHE": str(self.model_cache_dir / "hub"),
            }
        )
        response_queue: Queue[dict[str, Any]] = Queue()
        self._responses = response_queue
        self._stderr_lines.clear()
        self._process = subprocess.Popen(
            [str(self.python_path), "-u", str(self.worker_script)],
            cwd=str(self.worker_script.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation_flags,
            env=worker_environment,
        )
        process = self._process
        assert process.stdout is not None
        assert process.stderr is not None
        Thread(
            target=self._read_stdout,
            args=(process, response_queue),
            daemon=True,
            name="ccip-worker-stdout",
        ).start()
        Thread(target=self._read_stderr, args=(process,), daemon=True, name="ccip-worker-stderr").start()
        ready = self._wait_response(self.startup_timeout_seconds)
        if ready.get("event") != "ready" or ready.get("protocol") != WORKER_PROTOCOL_VERSION:
            self.close()
            raise WorkerProtocolError(f"CCIP worker 启动握手失败：{ready!r}{self._stderr_suffix()}")

    def _wait_response(self, timeout_seconds: float) -> dict[str, Any]:
        try:
            response = self._responses.get(timeout=timeout_seconds)
        except Empty as exc:
            if self._process is not None and self._process.poll() is not None:
                raise WorkerProtocolError(
                    f"CCIP worker 已退出，exit={self._process.returncode}.{self._stderr_suffix()}"
                ) from exc
            raise WorkerProtocolError(f"CCIP worker 无响应。{self._stderr_suffix()}") from exc
        if response.get("event") == "eof":
            raise WorkerProtocolError(f"CCIP worker 输出流已关闭。{self._stderr_suffix()}")
        return response

    def _require_running_process(self) -> subprocess.Popen[str]:
        if self._process is None or self._process.poll() is not None:
            raise WorkerProtocolError(f"CCIP worker 未运行。{self._stderr_suffix()}")
        return self._process

    def _read_stdout(
        self,
        process: subprocess.Popen[str],
        response_queue: Queue[dict[str, Any]],
    ) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            normalized = line.strip()
            if not normalized:
                continue
            try:
                payload = json.loads(normalized)
            except json.JSONDecodeError:
                self._stderr_lines.append(f"non-json stdout: {normalized[:300]}")
                continue
            if isinstance(payload, dict):
                response_queue.put(payload)
        response_queue.put({"event": "eof"})

    def _read_stderr(self, process: subprocess.Popen[str]) -> None:
        assert process.stderr is not None
        for line in process.stderr:
            normalized = line.strip()
            if normalized:
                self._stderr_lines.append(normalized[:500])

    def _stderr_suffix(self) -> str:
        if not self._stderr_lines:
            return ""
        return " worker stderr: " + " | ".join(self._stderr_lines)


def _encode_image(image: Image.Image) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    return b64encode(buffer.getvalue()).decode("ascii")
