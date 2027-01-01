"""Start the chat lab on a private loopback port and open the local URL."""

from __future__ import annotations

import argparse
import time
import webbrowser
from contextlib import ExitStack
from functools import cache
from http.client import HTTPConnection
from pathlib import Path

from cast_chat import builder
from probe_qwen3_chat import run_probe
from qwen3_cover import server

from lsteg.local.assets import Assets
from lsteg.local.cast import cast_batch
from lsteg.local.exchange import OPEN_MODES, Receive, Send, candidate_versions, export_key
from lsteg.local.fixed import fixed_trial
from lsteg.local.httpd import Lab, LocalServer, Progress
from lsteg.local.open_search import search
from lsteg.local.open_sender import judge, name_pool
from lsteg.local.samples import SAMPLES
from lsteg.local.selection import Trial, choose_chat
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.payload import generate_master_key
from lsteg.payload.compact_crypto import compact_frame_size
from lsteg.reporting.chat_robustness import Reader, check_chat
from lsteg.steg import open_chat, phrase_chat
from lsteg.steg.cast_chat import decode_cast
from lsteg.steg.cast_script import ROLES
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.fixed_chat import PhraseRow, decode_fixed, phrasebook
from lsteg.steg.qwen3_chat import CHAT_PROFILES, INCOMING, chat_profile, decode_chat

ROOT = Path(__file__).resolve().parents[1]
VOCABULARY = ROOT / "pages/data/chat-v1.json"


def fixed(secret: str, export: bool) -> dict[str, object]:
    master = generate_master_key() if export else None
    result = fixed_trial(VOCABULARY, secret, master=master)
    if master is not None:
        result.update(version="fixed", key=export_key(master))
    return result


def generate(
    assets: Assets, secret: str, version: str, progress: Progress, *, export: bool
) -> dict[str, object]:
    if version == "fixed":
        return fixed(secret, export)
    master = generate_master_key() if export else None
    wire = "v6" if version == "select" else version

    def trial(_: int, update: Progress) -> Trial:
        return run_probe(
            assets.server, assets.model, True, secret, update, version=wire, master=master
        )

    questions: tuple[str, ...] = INCOMING
    if version == "cast":
        metrics, messages, restored = cast_batch(builder(assets), secret, progress, master=master)
        questions = tuple(q for q, _ in ROLES)
    elif version == "select":
        metrics, messages, restored = choose_chat(secret, 3, trial, progress, cast=False)
    else:
        metrics, messages, restored = trial(1, progress)
    result: dict[str, object] = {
        "control": fixed(secret, export) if version in {"cast", "v6", "select"} else None,
        "metrics": metrics,
        "restored": restored,
        "turns": list(zip(questions[: len(messages)], messages, strict=True)),
    }
    if master is not None:
        result.update(version=wire, key=export_key(master))
    return result


def read_phrases(rows: tuple[str, ...], key: bytes, recover: bool) -> str:
    return phrase_chat.decode_phrases(rows, key, recover=recover)


def generate_open(assets: Assets, request: Send, progress: Progress) -> dict[str, object]:
    """Private topics are preferences for the sender only."""
    key = generate_master_key()
    started = time.perf_counter()
    if request.version == "open":
        with server(assets.server, assets.model) as conn:

            def propose(secret: str, master: bytes, index: int) -> tuple[tuple[str, ...], int]:
                def update(done: int, total: int) -> None:
                    if done % 32 < 5:
                        progress(f"{index} 案目　{done} / {total} ビット")

                return open_chat.encode_open(Qwen3Source(conn), secret, master, on_bits=update), 0

            metrics, rows, restored = search(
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
        metrics, rows, restored = search(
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
        "key": export_key(key),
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
        assets.prepare(progress)
        stack.close()
        session.cache_clear()
        n = min(len(messages) + int(request.recover or request.check), len(ROLES))
        tables = builder(assets)(n, progress)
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
    def experiment(sample: str, version: str, progress: Progress) -> dict[str, object]:
        return generate(assets, SAMPLES[sample], version, progress, export=False)

    def exchange(request: Send | Receive, progress: Progress) -> dict[str, object]:
        if isinstance(request, Send):
            if request.version not in ("fixed", "phrases"):
                assets.prepare(progress)
            if request.version in OPEN_MODES:
                return generate_open(assets, request, progress)
            return generate(assets, request.text, request.version, progress, export=True)
        return receive(assets, request, progress)

    return Lab(assets, experiment, exchange)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    assets = Assets.discover(ROOT / "artifacts/chat")
    with LocalServer(make_lab(assets), ROOT / "local") as local:
        print(f"Qwen3 Chat Lab: {local.url}/  (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(local.url)
        try:
            local.serve_forever()
        except KeyboardInterrupt:
            print("Stopping. Waiting for any active experiment to finish.")


if __name__ == "__main__":
    main()
