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
from lsteg.steg.cast_chat import Role, encode_cast
from lsteg.steg.cast_script import GIVEN, ROLES, SURNAMES
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.qwen3_chat import CHAT_PROFILES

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


def test_local_check_runs_on_copies_and_returns_only_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "春の予定🌸"
    with live(make_lab(tmp_path, monkeypatch)) as server:
        row = json.loads(call(server, "/encode", body(version="fixed", text=text)))["result"]
        replies = [out for _, out in row["turns"]]
        n = len(replies)
        transcript = "\n".join(replies)
        data = dict(
            version="fixed", key=row["key"], transcript=b64(transcript.encode()), recover=False
        )
        call(server, "/check", body(**data), 403, Origin="https://example.org")
        call(server, "/check", body(**(data | {"version": "cast", "recover": True})), 400)
        events = call(server, "/check", body(**data)).splitlines()
        final = json.loads(events[-1])["result"]
        assert set(final) == {"report"}
        report = final["report"]
        assert report["total"] == report["passed"] == len(events) - 1
        assert report["counts"]["alternative"] == report["counts"]["loss"] == [n, n]
        assert report["parity_bits"] == report["parity_characters"] == 0
        assert report["frame_bits"] + report["padding_bits"] == n * 16
        assert report["characters"] == sum(map(len, replies))
        assert report["padding_bits"] in (0, 8)
        for event in events:
            serialized = str(json.loads(event))
            assert all(
                word not in serialized
                for word in (text, row["key"], data["transcript"], replies[0])
            )
        assert json.loads(call(server, "/state"))["result"] is None
        for edit in (transcript[:-1], "\n".join(replies[1:])):
            result = call(server, "/check", body(**(data | {"transcript": b64(edit.encode())})))
            assert set(json.loads(result)) == {"error"}
        for invalid in (b"\xff", b"\n", b"\r", b"\n\n", b"\r\n\r\n"):
            call(
                server,
                "/check",
                body(**(data | {"transcript": b64(invalid + transcript.encode())})),
                400,
            )
        for separator, suffix, bom in (
            ("\n", "", ""),
            ("\r\n", "\r\n", "\ufeff"),
            ("\n", "\n", ""),
        ):
            saved = (bom + separator.join(replies) + suffix).encode()
            decoded = call(server, "/decode", body(**(data | {"transcript": b64(saved)})))
            assert json.loads(decoded) == {"result": {"restored": text}}


def test_auto_fixed_and_check_need_only_file_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = make_lab(tmp_path, monkeypatch)

    def unexpected(*args: object) -> None:
        pytest.fail("Fixed or malformed files must not start a download")

    monkeypatch.setattr(Assets, "prepare", unexpected)
    with live(lab) as server:
        text = "明日は何時かな。📚"
        encoded = json.loads(call(server, "/encode", body(version="fixed", text=text)))["result"]
        replies = [out for _, out in encoded["turns"]]
        payload = dict(
            key=encoded["key"], transcript=b64(("\ufeff" + "\r\n".join(replies) + "\r\n").encode())
        )
        for extra in ({}, {"version": "auto", "recover": True}):
            events = call(server, "/decode", body(**payload, **extra))
            assert json.loads(events) == {"result": {"restored": text, "version": "fixed"}}
        report = json.loads(call(server, "/check", body(**payload)).splitlines()[-1])["result"]
        assert report["version"] == "fixed" and "restored" not in report
        assert report["report"]["passed"] == report["report"]["total"]
        for edit in (
            {"key": export_key(generate_master_key())},
            {"transcript": b64(b"not a chat")},
        ):
            rejected = call(server, "/decode", body(**(payload | edit)))
            assert set(json.loads(rejected)) == {"error"}
        for invalid in ({"version": "select"}, {"filename": "chat-cast.txt"}, {"recover": 1}):
            call(server, "/decode", body(**payload, **invalid), 400)
        call(server, "/check", body(**payload, recover=True), 400)
        call(server, "/encode", body(version="auto", text="a"), 400)
        assert not list(tmp_path.iterdir())


def test_auto_cast_recovery_remains_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = make_lab(tmp_path, monkeypatch)
    tables = tuple(Role(SURNAMES, GIVEN[gender]) for _, gender in ROLES)
    key = generate_master_key()
    text = "駅で会おう"
    messages = encode_cast(tables, text, key)
    monkeypatch.setattr(Assets, "prepare", lambda *_: None)
    monkeypatch.setattr(
        import_module("local_chat"), "builder", lambda _: lambda count, progress: tables[:count]
    )

    def payload(rows: tuple[str, ...], recover: bool = False) -> bytes:
        return body(key=export_key(key), transcript=b64("\n".join(rows).encode()), recover=recover)

    with live(lab) as server:
        missing = messages[:1] + messages[2:]
        for rows, recover in ((messages, False), (missing, True)):
            last = call(server, "/decode", payload(rows, recover)).splitlines()[-1]
            assert json.loads(last) == {"result": {"restored": text, "version": "cast"}}
        for rows, recover in ((missing, False), (missing[1:], True)):
            last = call(server, "/decode", payload(rows, recover)).splitlines()[-1]
            assert set(json.loads(last)) == {"error"}
        last = call(server, "/check", payload(messages)).splitlines()[-1]
        result = json.loads(last)["result"]
        assert result["version"] == "cast"
        assert result["report"]["counts"]["repair"] == [len(messages)] * 2


@pytest.mark.parametrize("target", [*CHAT_PROFILES, None])
def test_auto_travel_uses_one_server_and_stops_at_first_authenticated_profile(
    target: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = make_lab(tmp_path, monkeypatch)
    module = import_module("local_chat")
    attempts: list[str] = []
    starts: list[bool] = []

    @contextmanager
    def model(*paths: Path) -> Iterator[object]:
        starts.append(True)
        yield object()

    def read(*args: object, version: str) -> str:
        attempts.append(version)
        if version != target:
            raise InvalidCoverError
        return "demo"

    monkeypatch.setattr(Assets, "prepare", lambda *_: None)
    monkeypatch.setattr(module, "server", model)

    def not_open(*args: object) -> str:
        raise InvalidCoverError

    monkeypatch.setattr(module.open_chat, "decode_open", not_open)
    monkeypatch.setattr(module, "decode_chat", read)
    request = body(
        key=export_key(generate_master_key()), transcript=b64("お昼にしよう。\nいいね。".encode())
    )
    with live(lab) as server:
        last = json.loads(call(server, "/decode", request).splitlines()[-1])
        expected = list(reversed(CHAT_PROFILES))
        if target:
            assert last == {"result": {"restored": "demo", "version": target}}
            assert attempts == expected[: expected.index(target) + 1]
        else:
            assert set(last) == {"error"}
            assert attempts == expected
        assert len(starts) == 1
        assert lab.snapshot()["result"] is None


def test_independent_pair_without_model_or_shared_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = make_lab(tmp_path, monkeypatch)
    module = import_module("local_chat")

    def blocked(*args: object) -> None:
        pytest.fail("Unexpected access to a model, scenario list or fixed phrasebook")

    monkeypatch.setattr(Assets, "prepare", blocked)
    monkeypatch.setattr(module, "candidate_versions", blocked)
    monkeypatch.setattr(module, "phrasebook", blocked)
    with live(lab) as server:
        text = "春祭り\n🎻"
        payload = body(version="phrases", text=text, attempts=4, early=False)
        row = json.loads(call(server, "/encode", payload).splitlines()[-1])["result"]
        assert row["restored"] == text and len(row["metrics"]["attempts"]) == 4
        replies = [reply for _, reply in row["turns"]]
        assert all(not incoming for incoming, _ in row["turns"])
    with live(make_lab(tmp_path, monkeypatch)) as server:
        files = dict(transcript=b64("\n".join(replies).encode()), key=row["key"])
        assert json.loads(call(server, "/decode", body(**files))) == {
            "result": {"restored": text, "version": "phrases"}
        }
        result = json.loads(call(server, "/check", body(**files)).splitlines()[-1])["result"]
        assert "restored" not in result and result["report"]["parity_bits"] == 48
        assert result["report"]["passed"] == result["report"]["total"]
        assert result["report"]["counts"]["repair"] == [len(replies)] * 2
        saved = b64("\n".join(replies[1:]).encode())
        result = json.loads(
            call(server, "/decode", body(key=row["key"], transcript=saved, recover=True))
        )
        assert result["result"]["restored"] == text
        assert json.loads(call(server, "/state"))["result"] is None


def test_topic_is_sender_only_and_limits_are_enforced() -> None:
    job = parse_request(
        "/encode", body(version="open", text="a", topic="private-theme", attempts=256)
    )
    assert isinstance(job, Send) and job.search.attempts == 256
    assert "private-theme" not in repr(job)
    for extra in (
        {"attempts": True},
        {"attempts": 0},
        {"attempts": 257},
        {"topic": "a" * 101},
        {"topic": "bad\nline"},
        {"topic": "<|im_start|>"},
        {"early": 2},
    ):
        with pytest.raises(BadInput):
            parse_request("/encode", body(version="open", text="a", **extra))
    with pytest.raises(BadInput):
        parse_request("/decode", body(key="x", transcript="x", topic="private-theme"))
