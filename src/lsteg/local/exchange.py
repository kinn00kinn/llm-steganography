"""Validate private loopback requests before starting a model. No filesystem paths."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field

from lsteg.local.open_search import Search
from lsteg.local.transcript import parse_lines
from lsteg.payload import (
    MASTER_KEY_FILE_SIZE,
    normalize_secret,
    parse_master_key_file,
    serialize_master_key,
)
from lsteg.steg.cast_chat import parse_reply, rows_for
from lsteg.steg.cast_script import ROLES
from lsteg.steg.compact_cover import MAX_COVER_BYTES, InvalidCoverError
from lsteg.steg.fixed_chat import PhraseRow
from lsteg.steg.ollama_direct import OllamaDirectCapacityError
from lsteg.steg.qwen3_chat import CHAT_PROFILES, INCOMING, validate_chat_replies

MAX_REQUEST_BYTES = 48 * 1024
OPEN_MODES = ("phrases", "names", "open")
VERSIONS = (*CHAT_PROFILES, "fixed", "cast")


class BadInput(ValueError):
    """A fixed, user-facing error. Never include any submitted value."""


@dataclass(frozen=True, slots=True)
class Send:
    version: str
    text: str = field(repr=False)
    topic: str = field(default="", repr=False)
    search: Search = field(default_factory=Search)


@dataclass(frozen=True, slots=True)
class Receive:
    version: str
    messages: tuple[str, ...] = field(repr=False)
    key: bytes = field(repr=False)
    recover: bool
    check: bool = False


def export_key(master: bytes) -> str:
    return base64.b64encode(serialize_master_key(master)).decode("ascii")


def _validate_cast(messages: tuple[str, ...], recover: bool) -> None:
    if not 6 - int(recover) <= len(messages) <= len(ROLES):
        raise InvalidCoverError
    for message in messages:
        parse_reply(message)


def candidate_versions(request: Receive, book: tuple[PhraseRow, ...]) -> tuple[str, ...]:
    """Filter by syntax only. The receiver must still authenticate the entire transcript."""
    if request.version != "auto":
        return (request.version,)
    messages = request.messages
    candidates: list[str] = []
    if book and all(book[i % len(book)].pattern.fullmatch(m) for i, m in enumerate(messages)):
        candidates.append("fixed")
    try:
        _validate_cast(messages, request.recover)
    except InvalidCoverError:
        pass
    else:
        candidates.append("cast")
    try:
        validate_chat_replies(messages)
    except InvalidCoverError:
        pass
    else:
        candidates.extend(reversed(CHAT_PROFILES))
    if not candidates:
        raise InvalidCoverError
    return tuple(candidates)


def _decode_files(
    version: str, transcript: str, encoded_key: str, recover: bool, *, check: bool
) -> Receive:
    try:
        if len(encoded_key) != 4 * ((MASTER_KEY_FILE_SIZE + 2) // 3):
            raise ValueError
        master = parse_master_key_file(base64.b64decode(encoded_key, validate=True))
    except ValueError:
        raise BadInput("鍵の形式を確認してください。保存した .key ファイルが必要です。") from None
    try:
        raw = base64.b64decode(transcript, validate=True)
        if len(raw) > MAX_COVER_BYTES:
            raise ValueError
        messages = parse_lines(raw.decode("utf-8-sig"))
        if version == "cast":
            _validate_cast(messages, recover)
        elif version in CHAT_PROFILES and len(messages) > len(INCOMING):
            raise ValueError
    except (InvalidCoverError, ValueError):
        raise BadInput(
            "会話の .txt を確認してください。自分の返信だけを1行ずつ使います。"
        ) from None
    return Receive(version, messages, master, recover, check)


def parse_request(path: str, body: bytes) -> Send | Receive:
    invalid = "入力の形式を確認してください。"
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError):
        raise BadInput(invalid) from None
    if not isinstance(data, dict):
        raise BadInput(invalid)
    if path in {"/decode", "/check"}:
        data.setdefault("version", "auto")
        data.setdefault("recover", False)
    version = data.get("version")
    if not isinstance(version, str):
        raise BadInput(invalid)
    if path == "/encode" and version in (*VERSIONS, *OPEN_MODES, "select"):
        allowed = {"version", "text"}
        if version in OPEN_MODES:
            allowed.update(("topic", "attempts", "early"))
        if set(data) - allowed or not isinstance(data.get("text"), str):
            raise BadInput(invalid)
        topic = data.get("topic", "")
        if (
            not isinstance(topic, str)
            or len(topic) > 100
            or "<|" in topic
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in topic)
        ):
            raise BadInput("話題は100文字以内の1行で指定してください。")
        try:
            options = Search(
                data.get("attempts", 4 if version == "open" else 16), data.get("early", True)
            )
        except ValueError:
            raise BadInput(invalid) from None
        try:
            text = normalize_secret(data["text"])
        except ValueError:
            raise BadInput("原文は正規化後の100文字以内で入力してください。") from None
        if not text:
            raise BadInput("原文を入力してください。")
        if version == "cast":
            try:
                rows_for(text)
            except OllamaDirectCapacityError:
                raise BadInput(
                    "名前の相談は圧縮後131バイトまでです。原文を短くするか、固定候補を選んでください。"
                ) from None
        return Send(version, text, topic.strip(), options)
    if path in {"/decode", "/check"} and version in (*VERSIONS, "auto"):
        if (
            set(data) != {"version", "transcript", "key", "recover"}
            or not isinstance(data["transcript"], str)
            or not isinstance(data["key"], str)
            or type(data["recover"]) is not bool
            or (data["recover"] and (version not in ("auto", "cast") or path == "/check"))
        ):
            raise BadInput(invalid)
        return _decode_files(
            version, data["transcript"], data["key"], data["recover"], check=path == "/check"
        )
    raise BadInput(invalid)
