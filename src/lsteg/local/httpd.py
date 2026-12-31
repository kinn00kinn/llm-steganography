"""A single, in-memory experiment. No file browser, user prompts or remote API."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

from lsteg.local.assets import AssetError, Assets
from lsteg.local.samples import SAMPLES
from lsteg.model.errors import ModelBackendError
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError
from lsteg.steg.qwen3_chat import CHAT_PROFILES

type Progress = Callable[[str], None]
type Experiment = Callable[[str, str, Progress], dict[str, object]]
_RUNS = {
    f"/run/{v}/{sample}": (sample, v)
    for v in (*CHAT_PROFILES, "select", "cast", "fixed")
    for sample in SAMPLES
}


class Lab:
    def __init__(self, assets: Assets, experiment: Experiment) -> None:
        self.assets = assets
        self.experiment = experiment
        self.lock = threading.Lock()
        self.busy = False
        self.stage = ""
        self.error = ""
        self.result: dict[str, object] | None = None
        self.sample = "6"
        self.version = "cast"

    def snapshot(self) -> dict[str, object]:
        with self.lock:
            return {
                "busy": self.busy,
                "stage": self.stage,
                "error": self.error,
                "sample": self.sample,
                "version": self.version,
                "result": self.result,
                "downloads": [
                    {"name": item.name, "bytes": item.size} for item in self.assets.missing()
                ],
            }

    def start(self, sample: str, version: str) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.busy = True
            self.result = None
            self.error = ""
            self.stage = "準備中"
            self.sample = sample
            self.version = version
        threading.Thread(target=self._run, daemon=False).start()
        return True

    def _progress(self, stage: str) -> None:
        with self.lock:
            self.stage = stage

    def _run(self) -> None:
        error = ""
        result = None
        try:
            if self.version != "fixed":
                self.assets.prepare(self._progress)
            result = self.experiment(self.sample, self.version, self._progress)
        except AssetError as exc:
            error = str(exc)
        except OllamaDirectCapacityError:
            error = "返信の長さ・通数・候補数の制限内で埋め込めませんでした。再試行できます。"
            if self.stage.endswith("ビット確定"):
                error = f"{self.stage}。{error}"
        except (InvalidCoverError, OllamaDirectDeterminismError):
            error = "復元を検証できませんでした。条件を確認して再試行してください。"
        except (ModelBackendError, OSError, ValueError):
            error = "モデルの版、ファイル、空き容量、GPU の状態を確認してください。"
        except Exception as exc:
            error = f"実験を完了できませんでした ({type(exc).__name__})。"
        finally:
            with self.lock:
                self.busy = False
                self.result = result
                self.error = error
                self.stage = ""


class LocalServer(ThreadingHTTPServer):
    def __init__(self, lab: Lab, static: Path) -> None:
        self.lab = lab
        self.files = {
            "/samples": ("application/json", json.dumps(SAMPLES).encode()),
            "/": ("text/html", (static / "index.html").read_bytes()),
            "/lab.css": ("text/css", (static / "lab.css").read_bytes()),
            "/lab.js": ("text/javascript", (static / "lab.js").read_bytes()),
        }
        super().__init__(("127.0.0.1", 0), _Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass

    def _reply(self, status: int, mime: str = "text/plain", data: bytes = b"") -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        server = cast(LocalServer, self.server)
        if self.headers.get("Host") != server.host:
            self._reply(403)
        elif self.path == "/state":
            self._reply(200, "application/json", json.dumps(server.lab.snapshot()).encode())
        elif self.path in server.files:
            self._reply(200, *server.files[self.path])
        else:
            self._reply(404)

    def do_POST(self) -> None:
        server = cast(LocalServer, self.server)
        if (
            self.headers.get("Host") != server.host
            or self.headers.get("Origin") != server.url
            or self.headers.get("X-Chat-Lab") != "1"
        ):
            self._reply(403)
        elif self.path not in _RUNS:
            self._reply(404)
        elif server.lab.start(*_RUNS[self.path]):
            self._reply(202)
        else:
            self._reply(409)
