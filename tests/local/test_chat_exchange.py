"""The private lab API returns authenticated results only to the request that started it."""

from __future__ import annotations

import base64
import json
import threading
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPConnection
from importlib import import_module
from pathlib import Path
from typing import cast

import pytest

from lsteg.local.assets import Assets
from lsteg.local.exchange import (
    MAX_REQUEST_BYTES,
    BadInput,
    Receive,
    Send,
    export_key,
    parse_request,
)
from lsteg.local.httpd import Lab, LocalServer, Progress
from lsteg.payload import generate_master_key, parse_master_key_file

ROOT = Path(__file__).resolve().parents[2]


def make_lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lab:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = import_module("local_chat")
    assets = Assets(tmp_path, tmp_path / "no-server", tmp_path / "no-model")
    return cast(Lab, module.make_lab(assets))


@contextmanager
def live(lab: Lab) -> Iterator[LocalServer]:
    with LocalServer(lab, ROOT / "local") as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def call(
    server: LocalServer, path: str, body: bytes | None = None, status: int = 200, **headers: str
) -> bytes:
    conn = HTTPConnection(server.host, timeout=10)
    try:
        h = {"Origin": server.url, "X-Chat-Lab": "1", "Content-Type": "application/json"}
        conn.request("GET" if body is None else "POST", path, body=body, headers=h | headers)
        res = conn.getresponse()
        assert res.status == status
        assert res.getheader("Cache-Control") == "no-store"
        if status == 200 and body is not None:
            assert res.getheader("Content-Type", "").startswith("application/x-ndjson")
        return res.read()
    finally:
        conn.close()


def body(**values: object) -> bytes:
    return json.dumps(values).encode()


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


@pytest.mark.parametrize(
    "text",
    [
        "  合言葉は A42 🍡\n次はか\u3099と e\u0301。\n",
        "😺" * 100,
        "か\u3099" * 100,
        "".join(chr(0x1F300 + i) for i in range(100)),
        "<p>本文</p>\t家族👪と会う",
    ],
)
def test_fixed_files_work_across_restarts(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    normalized = unicodedata.normalize("NFC", text)
    with live(make_lab(tmp_path, monkeypatch)) as server:
        request = body(text=text, version="fixed")
        row = json.loads(call(server, "/encode", request))["result"]
        assert row["version"] == "fixed" and row["restored"] == normalized
        key = row["key"]
        assert len(parse_master_key_file(base64.b64decode(key))) == 32
        again = json.loads(call(server, "/encode", request))["result"]
        assert again["key"] != key
        messages = [out for _, out in row["turns"]]
        assert json.loads(call(server, "/state"))["result"] is None
        assert key.encode() not in call(server, "/state")
    # The fresh server receives no plaintext or prior session state.
    with live(make_lab(tmp_path, monkeypatch)) as server:
        encoded = ("\ufeff" + "\r\n".join(messages) + "\r\n").encode()
        payload = dict(version="fixed", key=key, transcript=b64(encoded), recover=False)
        result = json.loads(call(server, "/decode", body(**payload)))
        assert result == {"result": {"restored": normalized}}
        for change in (
            {"key": again["key"]},
            {"transcript": b64(b"X" + encoded)},
            {"transcript": b64("\n".join(messages[1:]).encode())},
        ):
            rejected = json.loads(call(server, "/decode", body(**(payload | change))))
            assert set(rejected) == {"error"}
        assert json.loads(call(server, "/state"))["result"] is None
        assert not list(tmp_path.iterdir())


def test_private_input_limits_and_origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with live(make_lab(tmp_path, monkeypatch)) as server:
        req = body(text="demo", version="fixed")
        for h in ({"Origin": "https://example.org"}, {"Host": "foreign.test"}, {"X-Chat-Lab": ""}):
            call(server, "/encode", req, 403, **h)
        call(server, "/encode", req, 400, **{"Content-Type": "text/plain"})
        call(server, "/decode", b"x" * (MAX_REQUEST_BYTES + 1), 413)
        call(server, "/decode", None, 404)
        call(server, "/encode", None, 404)
        for req in (
            b"[]",
            b"{",
            b"\xff",
            body(text="x", version="bad"),
            body(text="", version="fixed"),
            body(version="cast", text="😀" * 101),
            body(version="cast", text="\udc00"),
            body(version="cast", text="".join(chr(0x1F300 + i) for i in range(100))),
            body(version="fixed", text="ok", extra=1),
        ):
            call(server, "/encode", req, 400)
        for bad in (
            {"recover": True},
            {"key": "!!!"},
            {"key": b64(bytes(40))},
            {"transcript": "invalid!"},
            {"transcript": b64(b"\xff")},
            {"transcript": b64(b"x\n\ny")},
            {"key": None},
            {"version": "select"},
            {"version": "cast", "transcript": b64(b"abcd\n" * 6)},
        ):
            data = dict(
                key=export_key(generate_master_key()),
                version="fixed",
                transcript=b64(b"abc"),
                recover=False,
            )
            call(server, "/decode", body(**(data | bad)), 400)
        assert not server.lab.snapshot()["busy"]


def test_private_lock_and_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = make_lab(tmp_path, monkeypatch)
    marker = "do-not-retain"
    request = body(version="fixed", text=marker)

    def fail(job: Send | Receive, progress: Progress) -> dict[str, object]:
        assert lab.snapshot()["busy"]
        assert marker not in repr(job) and marker not in str(lab.snapshot())
        assert not lab.start("6", "fixed")
        progress("working")
        raise RuntimeError(marker)

    lab.exchange = fail
    with live(lab) as server:
        assert lab.reserve_private()
        call(server, "/encode", request, 409)
        lab.release_private()
        events = call(server, "/encode", request)
        assert marker.encode() not in events
        stage, failure = map(json.loads, events.splitlines())
        assert stage == {"stage": "working"} and set(failure) == {"error"}
        assert not lab.snapshot()["busy"] and lab.snapshot()["result"] is None


def test_disallow_unsupported_request_shapes() -> None:
    with pytest.raises(BadInput):
        parse_request("/decode", body(version="fixed", key="path"))
    with pytest.raises(BadInput):
        parse_request("/encode", body(version=["fixed"], text="test"))
