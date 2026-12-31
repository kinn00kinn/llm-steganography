"""Validate private loopback requests before starting a model. No filesystem paths."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field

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
from lsteg.steg.ollama_direct import OllamaDirectCapacityError
from lsteg.steg.qwen3_chat import CHAT_PROFILES, INCOMING

MAX_REQUEST_BYTES = 48 * 1024
VERSIONS = (*CHAT_PROFILES, "fixed", "cast")


class BadInput(ValueError):
    """A fixed, user-facing error. Never include any submitted value."""


@dataclass(frozen=True, slots=True)
class Send:
    version: str
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Receive:
    version: str
    messages: tuple[str, ...] = field(repr=False)
    key: bytes = field(repr=False)
    recover: bool
    check: bool = False


def export_key(master: bytes) -> str:
    return base64.b64encode(serialize_master_key(master)).decode("ascii")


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
            if not 6 - int(recover) <= len(messages) <= len(ROLES):
                raise ValueError
            for message in messages:
                parse_reply(message)
        elif version != "fixed" and len(messages) > len(INCOMING):
            raise ValueError
    except (InvalidCoverError, ValueError):
        raise BadInput(
            "会話の方式と .txt を確認してください。自分の返信だけを1行ずつ使います。"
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
    version = data.get("version")
    if not isinstance(version, str):
        raise BadInput(invalid)
    if path == "/encode" and version in (*VERSIONS, "select"):
        if set(data) != {"version", "text"} or not isinstance(data["text"], str):
            raise BadInput(invalid)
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
        return Send(version, text)
    if path in {"/decode", "/check"} and version in VERSIONS:
        if (
            set(data) != {"version", "transcript", "key", "recover"}
            or not isinstance(data["transcript"], str)
            or not isinstance(data["key"], str)
            or type(data["recover"]) is not bool
            or (data["recover"] and (version != "cast" or path == "/check"))
        ):
            raise BadInput(invalid)
        return _decode_files(
            version, data["transcript"], data["key"], data["recover"], check=path == "/check"
        )
    raise BadInput(invalid)
