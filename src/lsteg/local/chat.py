"""Local sender and receiver. Only generation and scoring see the sender's topic."""

from __future__ import annotations

import time
from contextlib import ExitStack
from functools import cache
from http.client import HTTPConnection
from pathlib import Path

from lsteg.local.assets import Assets
from lsteg.local.exchange import Receive, Send, candidate_versions, export_key
from lsteg.local.httpd import Lab, Progress
from lsteg.local.open_search import search
from lsteg.local.open_sender import judge, name_pool
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.model.qwen3_runtime import server
from lsteg.payload import generate_master_key
from lsteg.payload.compact_crypto import compact_frame_size
from lsteg.reporting.chat_robustness import Reader, check_chat
from lsteg.steg import open_chat, phrase_chat
from lsteg.steg.cast_chat import cast_tables, decode_cast
from lsteg.steg.cast_script import ROLES
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.fixed_chat import PhraseRow, decode_fixed, phrasebook
from lsteg.steg.qwen3_chat import CHAT_PROFILES, chat_profile, decode_chat

VOCABULARY = Path(__file__).resolve().parents[3] / "pages/data/chat-v1.json"


def read_phrases(rows: tuple[str, ...], key: bytes, recover: bool) -> str:
    return phrase_chat.decode_phrases(rows, key, recover=recover)


def generate(assets: Assets, request: Send, progress: Progress) -> dict[str, object]:
    """Private topics are preferences for the sender only."""
    key = request.key if request.key is not None else generate_master_key()
    started = time.perf_counter()
    if request.version == "open":
        with server(assets.server, assets.model) as conn:

            def propose(secret: str, master: bytes, index: int) -> tuple[tuple[str, ...], int]:
                def update(done: int, total: int) -> None:
                    if done % 32 < 5:
                        progress(f"{index} 案目　{done} / {total} ビット")

                return open_chat.encode_open(Qwen3Source(conn), secret, master, on_bits=update), 0

            metrics, rows, _ = search(
                request.text,
                key,
                open_chat.PROFILE.revision,
                propose,
                lambda m, k, _: open_chat.decode_open(Qwen3Source(conn), m, k),
                progress,
                request.search,
                rating=lambda m: judge(Qwen3Source(conn), request.topic, m),
            )
        progress("受信側でモデルを再起動し、送信文だけで照合中")
        with server(assets.server, assets.model) as conn:
            restored = open_chat.decode_open(Qwen3Source(conn), rows, key)
    else:
        if request.version == "names":
            with server(assets.server, assets.model) as conn:
                pool = name_pool(Qwen3Source(conn), request.topic, progress)
        else:
            pool = name_pool(None, "", progress)
        metrics, rows, _ = search(
            request.text,
            key,
            phrase_chat.REVISION,
            pool.propose,
            read_phrases,
            progress,
            request.search,
        )
        restored = read_phrases(rows, key, False)
    if restored != request.text:
        raise InvalidCoverError
    metrics["search_seconds"] = round(time.perf_counter() - started, 2)
    return {
        "version": request.version,
        "metrics": metrics,
        "restored": restored,
        **({"key": export_key(key)} if request.key is None else {}),
        "turns": [("", row) for row in rows],
    }


def receive(assets: Assets, request: Receive, progress: Progress) -> dict[str, object]:
    with ExitStack() as stack:
        return _receive(assets, request, progress, stack)


def _receive(
    assets: Assets, request: Receive, progress: Progress, stack: ExitStack
) -> dict[str, object]:
    @cache
    def session() -> HTTPConnection:
        assets.prepare(progress)
        return stack.enter_context(server(assets.server, assets.model))

    messages, key = request.messages, request.key
    book: tuple[PhraseRow, ...] = ()

    def run(version: str, read: Reader) -> dict[str, object]:
        result: dict[str, object] = {}
        if request.version == "auto":
            result["version"] = version
        if not request.check:
            result["restored"] = read(
                messages, key, request.recover and version in ("cast", "phrases")
            )
            return result

        def bit_count(text: str) -> int:
            if version in ("cast", "fixed", "phrases", "open"):
                return compact_frame_size(text, dense=True) * 8
            return transport_bits(text, chat_profile(version=version))

        result["report"] = check_chat(
            messages,
            key,
            read,
            bit_count,
            progress,
            cast=version == "cast",
            phrases=version == "phrases",
            book=book if version == "fixed" else (),
        )
        return result

    # Try the new protocols before reading any historical script or phrasebook.
    if request.version == "auto":
        try:
            return run("phrases", read_phrases)
        except InvalidCoverError:
            pass
        try:
            open_chat.validate_replies(messages)
        except InvalidCoverError:
            pass
        else:
            progress("送信文だけで自由文を確認中")
            try:
                return run(
                    "open", lambda m, k, _: open_chat.decode_open(Qwen3Source(session()), m, k)
                )
            except InvalidCoverError:
                pass
    # Compatibility with pre-existing files only.
    if request.version in ("auto", "fixed"):
        book = phrasebook(VOCABULARY.read_bytes())
    candidates = candidate_versions(request, book)
    if "fixed" in candidates:
        try:
            return run("fixed", lambda m, k, _: decode_fixed(book, m, k))
        except InvalidCoverError:
            if len(candidates) == 1:
                raise

    # Never prepare or download the model for a fixed-only transcript.
    progress("モデルの照合と起動")
    if "cast" in candidates:
        n = min(len(messages) + int(request.recover or request.check), len(ROLES))
        tables = cast_tables(Qwen3Source(session()), n)
        try:
            return run("cast", lambda m, k, recover: decode_cast(tables, m, k, recover=recover))
        except InvalidCoverError:
            if not any(v in CHAT_PROFILES for v in candidates):
                raise

    def reader(profile: str) -> Reader:
        return lambda m, k, _: decode_chat(Qwen3Source(session()), m, k, version=profile)

    for version in candidates:
        if version not in CHAT_PROFILES:
            continue
        progress(f"鎌倉旅行 {version} を確認中")
        try:
            return run(version, reader(version))
        except InvalidCoverError:
            continue
    raise InvalidCoverError


def make_lab(assets: Assets) -> Lab:
    def exchange(request: Send | Receive, progress: Progress) -> dict[str, object]:
        if isinstance(request, Receive):
            return receive(assets, request, progress)
        if request.version != "phrases":
            assets.prepare(progress)
        return generate(assets, request, progress)

    return Lab(assets, exchange)
