from __future__ import annotations

import unicodedata
import zlib

import pytest

from lsteg.payload import (
    decode_compact_secure_text_payload,
    encode_compact_secure_text_payload,
    generate_master_key,
)
from lsteg.payload.chat_text import choose_storage, restore_storage
from lsteg.payload.compact_crypto import dense_frame_size
from lsteg.payload.errors import AuthenticationError, MalformedPayloadError, SecretTooLongError
from lsteg.steg.compact_cover import transport_bits
from lsteg.steg.qwen3_chat import DENSE_PROFILE, PROFILE


@pytest.mark.parametrize(
    "text",
    [
        "",
        "おはよう",
        "か\u3099",
        "¥‾\\~",
        "漢字",
        "ｶﾀｶﾅ",
        "ABC\x00",
        "𠀀" * 100,
        "🙂天気",
        "かなカナABCｵﾊﾖｳですかね" * 6,
        "昨日は雨で今日は晴れ" * 10,
        "x" * 100,
        "".join(chr(0x4E00 + i) for i in range(100)),
        "अच्छा！",  # noqa: RUF001
    ],
)
def test_dense_round_trip(text: str) -> None:
    key = generate_master_key()
    frame = encode_compact_secure_text_payload(text, key, dense=True).frame
    assert dense_frame_size(frame[:2]) == len(frame)
    assert transport_bits(text, DENSE_PROFILE) == 8 * len(frame)
    assert transport_bits(text, PROFILE) >= 8 * len(frame) + 16
    assert decode_compact_secure_text_payload(frame, key, dense=True) == unicodedata.normalize(
        "NFC", text
    )
    with pytest.raises(MalformedPayloadError):
        decode_compact_secure_text_payload(frame, key)
    with pytest.raises(AuthenticationError):
        decode_compact_secure_text_payload(bytes([frame[0] ^ 2]) + frame[1:], key, dense=True)
    with pytest.raises(MalformedPayloadError):
        decode_compact_secure_text_payload(frame + b"x", key, dense=True)


def test_dense_bounds_and_known_storage() -> None:
    assert choose_storage("あアー") == (6, bytes([1, 87, 207]))
    assert restore_storage(6, b"\xffA\xff\xb1") == "Aｱ"
    for message, before, after in (("ゴイゴイスー", 376, 288), ("スーを差し上げます", 472, 328)):
        assert transport_bits(message, PROFILE) == before
        assert transport_bits(message, DENSE_PROFILE) == after
    with pytest.raises(SecretTooLongError):
        encode_compact_secure_text_payload("あ" * 101, generate_master_key(), dense=True)
    with pytest.raises(MalformedPayloadError):
        dense_frame_size(b"\x21\x91")
    for data in (b"\xff", b"\x81", b"\xff\x81", b"\xf1"):
        with pytest.raises(MalformedPayloadError):
            restore_storage(6, data)
    stream = zlib.compress(b"abc", wbits=-15)
    for data in (stream[:-1], stream + b"!", zlib.compress(b"x" * 401, wbits=-15)):
        with pytest.raises(MalformedPayloadError):
            restore_storage(1, data)
