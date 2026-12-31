from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import time
import zipfile
from http.client import HTTPConnection
from pathlib import Path

import pytest

from lsteg.local import assets
from lsteg.local.assets import AssetError, Assets, Download
from lsteg.local.httpd import Lab, LocalServer, Progress
from lsteg.local.samples import SAMPLES
from lsteg.steg.compact_cover import InvalidCoverError

ROOT = Path(__file__).resolve().parents[2]


def test_bootstrap_downloads_verified_files_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("lib/ollama/llama-server.exe", b"runtime")
    blobs = {"model": b"model", "runtime": archive.getvalue()}
    for name, blob in blobs.items():
        monkeypatch.setattr(
            assets, name.upper(), Download(name, name, len(blob), hashlib.sha256(blob).hexdigest())
        )
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    calls = []

    def fetch(url: str, timeout: int) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(blobs[url])

    monkeypatch.setattr(assets, "urlopen", fetch)
    files = Assets.discover(tmp_path)
    messages: list[str] = []
    files.prepare(messages.append)
    files.prepare(messages.append)
    assert calls == ["runtime", "model"]
    assert not files.missing() and messages[-1].endswith("100%")
    assert files.model.read_bytes() == b"model"
    assert files.server.read_bytes() == b"runtime"


@pytest.mark.parametrize("content", [b"123", b"12345", b"123456"])
def test_invalid_download_never_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    runtime = tmp_path / "installed"
    runtime.touch()
    files = Assets(tmp_path, runtime, tmp_path / "target")
    monkeypatch.setattr(
        assets, "MODEL", Download("model", "url", 5, hashlib.sha256(b"model").hexdigest())
    )
    monkeypatch.setattr(assets, "urlopen", lambda url, timeout: io.BytesIO(content))
    with pytest.raises(AssetError):
        files.prepare(lambda msg: None)
    assert not files.model.exists()


def test_loopback_lab(tmp_path: Path) -> None:
    ready = threading.Event()
    release = threading.Event()
    fake = tmp_path / "exists"
    fake.touch()

    def experiment(sample: str, version: str, progress: Progress) -> dict[str, object]:
        progress("checking")
        ready.set()
        if not release.wait(5) or version == "v1":
            raise InvalidCoverError("private detail")
        return {"length": len(SAMPLES[sample]), "version": version}

    lab = Lab(Assets(tmp_path, fake, fake), experiment)
    with LocalServer(lab, ROOT / "local") as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        headers = {"Origin": server.url, "X-Chat-Lab": "1"}

        def request(path: str, status: int, method: str = "GET", **extra: str) -> bytes:
            conn = HTTPConnection(server.host, timeout=5)
            try:
                conn.request(method, path, headers=extra)
                res = conn.getresponse()
                assert res.status == status
                assert res.getheader("Cache-Control") == "no-store"
                return res.read()
            finally:
                conn.close()

        def finish() -> None:
            for _ in range(100):
                if not lab.snapshot()["busy"]:
                    return
                time.sleep(0.01)
            pytest.fail("experiment timed out")

        try:
            assert b"lab.js" in request("/", 200)
            request("/lab.js", 200)
            request("/lab.css", 200)
            assert json.loads(request("/samples", 200)) == SAMPLES
            request("/../README.md", 404)
            request("/state", 403, Host="foreign.test")
            request("/run/v2/6", 403, "POST", Origin=server.url)
            request("/run/v2/6", 403, "POST", **{**headers, "Origin": "https://example.org"})
            request("/run/v2/7", 404, "POST", **headers)
            request("/run/v2/19", 202, "POST", **headers)
            assert ready.wait(3)
            request("/run/v2/6", 409, "POST", **headers)
            assert json.loads(request("/state", 200))["stage"] == "checking"
            release.set()
            finish()
            assert json.loads(request("/state", 200))["result"] == {"length": 19, "version": "v2"}
            request("/run/v3/106", 404, "POST", **headers)
            request("/run/v7/37", 404, "POST", **headers)
            for version in ("v3", "v4", "v5", "v6", "cast", "select", "fixed"):
                for key in ("37", "48", "100", "tail"):
                    request(f"/run/{version}/{key}", 202, "POST", **headers)
                    finish()
                    state = json.loads(request("/state", 200))
                    assert state["sample"] == key and state["version"] == version
                    assert state["result"] == {"length": len(SAMPLES[key]), "version": version}
            request("/run/v1/9", 202, "POST", **headers)
            finish()
            state = json.loads(request("/state", 200))
            assert state["result"] is None and state["error"]
            assert "private detail" not in str(state)
        finally:
            release.set()
            server.shutdown()
            worker.join()


def test_site_links_to_launcher_and_pinned_assets() -> None:
    home = (ROOT / "index.html").read_text(encoding="utf-8")
    assert 'href="./model.html"' in home
    site = (ROOT / "model.html").read_text(encoding="utf-8")
    launcher = (ROOT / "start-chat.cmd").read_text(encoding="utf-8")
    assert "git clone https://github.com/kinn00kinn/llm-steganography.git" in site
    assert "start-chat.cmd" in site and "scripts/local_chat.py" in launcher
    assert assets.MODEL_TAG in site and assets.RUNTIME.name in site
    assert "--frozen" in launcher and "Get-FileHash" in launcher


def test_local_examples_match_public_texts_without_truncation() -> None:
    script = (ROOT / "pages/chat.js").read_text(encoding="utf-8")
    examples = re.findall(r'\{ label: \d+, text: "([^"]+)" \}', script)
    assert [*list(SAMPLES.values())[:5], SAMPLES["100"] + SAMPLES["tail"]] == examples
    assert [len(text) for text in SAMPLES.values()] == [6, 9, 19, 37, 48, 100, 6]
