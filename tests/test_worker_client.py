from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path
from queue import Empty, Queue
from types import SimpleNamespace

import pytest

from identity_embedding.worker_client import CcipWorkerClient


def test_worker_client_persistent_protocol(tmp_path) -> None:
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(
        """import json
import sys

print(json.dumps({"event": "ready", "protocol": 1}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    result = {"method": request["method"], "model": request["model"]}
    print(json.dumps({"id": request["id"], "ok": True, "result": result}), flush=True)
""",
        encoding="utf-8",
    )
    client = CcipWorkerClient(
        python_path=Path(sys.executable),
        worker_script=worker_script,
        model_cache_dir=tmp_path / "model-cache",
        model="test-model",
        image_size=384,
        startup_timeout_seconds=5.0,
        request_timeout_seconds=5.0,
    )
    try:
        first = client.health()
        second = client.request("second")
        assert first == {"method": "health", "model": "test-model"}
        assert second == {"method": "second", "model": "test-model"}
        assert client.running is True
    finally:
        client.close()

    assert client.running is False


def test_retired_worker_stdout_cannot_pollute_new_response_queue(tmp_path) -> None:
    client = CcipWorkerClient(
        python_path=Path(sys.executable),
        worker_script=tmp_path / "worker.py",
        model_cache_dir=tmp_path / "model-cache",
        model="test-model",
        image_size=384,
    )
    retired_queue: Queue[dict] = Queue()
    active_queue: Queue[dict] = Queue()
    client._responses = active_queue
    retired_process = SimpleNamespace(stdout=StringIO('{"event":"ready","protocol":1}\n'))

    client._read_stdout(retired_process, retired_queue)

    assert retired_queue.get_nowait() == {"event": "ready", "protocol": 1}
    assert retired_queue.get_nowait() == {"event": "eof"}
    with pytest.raises(Empty):
        active_queue.get_nowait()
