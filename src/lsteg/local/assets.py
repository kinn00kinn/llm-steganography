"""Locate compatible installations or fetch pinned files into an isolated cache."""

from __future__ import annotations

import hashlib
import os
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from lsteg.model.qwen3_local import GGUF_SHA256

MODEL_TAG = "huihui_ai/qwen3-abliterated:8b-v2-q4_K_M"
_SERVER = Path("lib/ollama/llama-server.exe")
_INSTALLED_EXE_SHA256 = "36cc62ecc9d8beb56950675bdd8fb5d1551a7fdaee19f72736f43be213d545df"


@dataclass(frozen=True)
class Download:
    name: str
    url: str
    size: int
    digest: str


MODEL = Download(
    "Qwen3 8B",
    f"https://registry.ollama.ai/v2/huihui_ai/qwen3-abliterated/blobs/sha256:{GGUF_SHA256}",
    5_027_779_392,
    GGUF_SHA256,
)
RUNTIME = Download(
    "Ollama 0.30.11",
    "https://github.com/ollama/ollama/releases/download/v0.30.11/ollama-windows-amd64.zip",
    1_496_704_411,
    "43d534c10040ea676c99af19836377a315daa8cb3bb6c3d9d609b4c23dd37b88",
)


class AssetError(Exception):
    """Safe to display. Never include a local path or redirect URL."""


def _download(file: Download, dest: Path, progress: Callable[[str], None]) -> None:
    progress(f"{file.name} を取得中 0%")
    digest = hashlib.sha256()
    size = 0
    # Only fixed public URLs are accepted. Never install an incomplete download.
    with dest.open("xb") as stream, urlopen(file.url, timeout=60) as response:
        while chunk := response.read(1024 * 1024):
            size += len(chunk)
            if size > file.size:
                raise AssetError(f"{file.name} のサイズが一致しません。")
            digest.update(chunk)
            stream.write(chunk)
            progress(f"{file.name} を取得中 {size * 100 // file.size}%")
    if size != file.size or digest.hexdigest() != file.digest:
        raise AssetError(f"{file.name} の照合に失敗しました。再度お試しください。")


@dataclass(frozen=True)
class Assets:
    cache: Path
    server: Path
    model: Path

    @classmethod
    def discover(cls, cache: Path) -> Assets:
        server = cache / "ollama-0.30.11" / _SERVER
        if appdata := os.environ.get("LOCALAPPDATA"):
            installed = Path(appdata) / "Programs/Ollama" / _SERVER
            if installed.is_file():
                with installed.open("rb") as exe:
                    if hashlib.file_digest(exe, "sha256").hexdigest() == _INSTALLED_EXE_SHA256:
                        server = installed
        model = cache / f"sha256-{GGUF_SHA256}"
        models = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama/models")
        existing = models / "blobs" / model.name
        if existing.is_file() and existing.stat().st_size == MODEL.size:
            model = existing
        return cls(cache, server, model)

    def missing(self) -> list[Download]:
        result = []
        if not self.server.is_file():
            result.append(RUNTIME)
        if not self.model.is_file():
            result.append(MODEL)
        return result

    def prepare(self, progress: Callable[[str], None]) -> None:
        for item in self.missing():
            self.cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.cache) as tmp:
                path = Path(tmp) / "download"
                if item is MODEL and self.model.parent != self.cache:
                    raise AssetError("既存のモデルが移動されました。起動し直してください。")
                try:
                    _download(item, path, progress)
                except OSError as exc:
                    raise AssetError(
                        f"{item.name} を取得できません。接続と空き容量をご確認ください。"
                    ) from exc
                if item is MODEL:
                    path.replace(self.model)
                else:
                    progress("推論用ファイルを展開中")
                    unpacked = Path(tmp) / "extracted"
                    with zipfile.ZipFile(path) as archive:
                        archive.extractall(unpacked)
                    if not (unpacked / _SERVER).is_file():
                        raise AssetError("配布ファイルに llama-server がありません。")
                    unpacked.rename(self.cache / "ollama-0.30.11")
