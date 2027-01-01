"""Loopback-only chat lab. Private jobs stream back to the initiating request."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

from lsteg.local.assets import AssetError, Assets
from lsteg.local.exchange import MAX_REQUEST_BYTES, BadInput, Receive, Send, parse_request
from lsteg.local.samples import SAMPLES
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError

type Progress = Callable[[str], None]
type Exchange = Callable[[Send | Receive, Progress], dict[str, object]]


class Lab:
    """One streaming request at a time. No history or per-user result cache."""

    def __init__(self, assets: Assets, exchange: Exchange) -> None:
        self.assets = assets
        self.exchange = exchange
        self.lock = threading.Lock()

    def snapshot(self) -> dict[str, object]:
        return {
            "busy": self.lock.locked(),
            "result": None,  # Compatibility with older lab clients.
            "downloads": [
                {"name": item.name, "bytes": item.size} for item in self.assets.missing()
            ],
        }


class LocalServer(ThreadingHTTPServer):
    daemon_threads = False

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
    timeout = 15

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

    def _event(self, name: str, data: object) -> None:
        self.wfile.write(json.dumps({name: data}).encode("ascii") + b"\n")
        self.wfile.flush()

    def _reject_upload(self, status: int) -> None:
        # Closing a Windows socket with unread POST bytes can lose the rejection.
        # Discard at most a small, declared body. Never parse a rejected request.
        length = self.headers.get("Content-Length", "")
        if length.isascii() and length.isdigit() and len(length) <= 6:
            self.connection.settimeout(0.5)
            try:
                self.rfile.read(min(int(length), 65536))
            except OSError:
                return
        self._reply(status)

    def _private(self, lab: Lab) -> None:
        sizes = self.headers.get_all("Content-Length", [])
        if (
            "Transfer-Encoding" in self.headers
            or len(sizes) != 1
            or not sizes[0].isascii()
            or not sizes[0].isdigit()
            or len(sizes[0]) > 6
            or self.headers.get_content_type() != "application/json"
        ):
            self._reject_upload(400)
            return
        length = int(sizes[0])
        if length > MAX_REQUEST_BYTES:
            self._reject_upload(413)
            return
        try:
            body = self.rfile.read(length)
            if len(body) != length:
                self._reply(400)
                return
            request = parse_request(self.path, body)
        except BadInput as exc:
            self._reply(400, data=str(exc).encode())
            return
        except OSError:
            return
        if not lab.lock.acquire(blocking=False):
            self._reply(409)
            return
        try:
            # A single HTTP/1.0 response carries progress and the verified result.
            # Never put private inputs, keys or results in Lab or /state.
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Connection", "close")
            self.end_headers()

            def progress(stage: str) -> None:
                self._event("stage", stage)

            try:
                result = lab.exchange(request, progress)
            except AssetError as exc:
                self._event("error", str(exc))
            except OllamaDirectCapacityError:
                self._event(
                    "error",
                    "この方式の上限を超えました。メモを短くするか、名前の提案を試してください。",
                )
            except (InvalidCoverError, OllamaDirectDeterminismError):
                self._event(
                    "error",
                    "復元できません。本文と鍵の組み合わせ、返信の抜けや順番を確認してください。",
                )
            except Exception:
                self._event("error", "処理に失敗しました。モデルと実行環境を確認してください。")
            else:
                self._event("result", result)
        except OSError:
            # The initiating tab closed. No other client can retrieve the response.
            pass
        finally:
            lab.lock.release()

    def do_POST(self) -> None:
        server = cast(LocalServer, self.server)
        if (
            self.headers.get("Host") != server.host
            or self.headers.get("Origin") != server.url
            or self.headers.get("X-Chat-Lab") != "1"
        ):
            self._reject_upload(403)
        elif self.path in {"/encode", "/decode", "/check"}:
            self._private(server.lab)
        else:
            self._reject_upload(404)
