"""Start and stop the pinned, offline Qwen3 backend on loopback."""

from __future__ import annotations

import hashlib
import http.client
import os
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from lsteg.model.qwen3_local import CONTEXT, GGUF_SHA256, LLAMA_REVISION


@contextmanager
def server(executable: Path, model: Path) -> Iterator[http.client.HTTPConnection]:
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != GGUF_SHA256:
            raise ValueError("unexpected GGUF digest")
    env = os.environ.copy()
    folder = executable.parent
    cuda = folder / "cuda_v12"
    if (cuda / "ggml-cuda.dll").is_file():
        env["PATH"] = os.pathsep.join([str(cuda), str(folder), env["PATH"]])
        env["GGML_BACKEND_PATH"] = str(cuda / "ggml-cuda.dll")
    version = subprocess.run(
        [str(executable), "--version"],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=15,
    )
    if LLAMA_REVISION.encode() not in version.stdout:
        raise ValueError("unexpected llama-server revision")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        str(executable),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--offline",
        "--no-webui",
        "--no-slots",
        "-c",
        str(CONTEXT),
        "-np",
        "1",
        "-ngl",
        "99",
        "--cache-ram",
        "0",
        "--log-verbosity",
        "0",
    ]
    proc = subprocess.Popen(args, env=env)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("llama-server stopped during startup")
            try:
                conn.request("GET", "/health")
                response = conn.getresponse()
                response.read()
                if response.status == 200 and proc.poll() is None:
                    break
            except OSError:
                conn.close()
            time.sleep(0.3)
        else:
            raise TimeoutError("model load timeout")
        yield conn
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
