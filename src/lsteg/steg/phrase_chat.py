"""Four phrases per row, independent of the sender's vocabulary and scorer.

CRC-32 is a public many-to-one label, not an integrity check. Only the recovered
compact payload is authenticated. The wording is not signed.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from math import ceil

from lsteg.coding.erasure import restore_blocks, with_parity
from lsteg.payload import (
    COMPACT_FIXED_OVERHEAD,
    MAX_SECRET_UTF8_BYTES,
    PayloadCodecError,
    decode_compact_secure_text_payload,
    derive_keys,
    encode_compact_secure_text_payload,
)
from lsteg.payload.compact_crypto import dense_frame_size
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.whitening import xor_whiten

REVISION = "open-phrases-v1"
WIDTH = 6
_MIN = ceil(COMPACT_FIXED_OVERHEAD / WIDTH) + 1
_MAX = ceil((COMPACT_FIXED_OVERHEAD + MAX_SECRET_UTF8_BYTES) / WIDTH) + 1
type Render = Callable[[int, tuple[int, ...]], str]


def phrase_label(word: str) -> int:
    return zlib.crc32(word.encode("utf-8")) & 4095


def read_row(text: str) -> bytes:
    parts = text.split("、")
    if (
        len(parts) != 4
        or len(text) > 256
        or any(not p or p.strip() != p for p in parts)
        or any(c in text for c in "\r\n\u200b")
    ):
        raise InvalidCoverError
    value = 0
    for part in parts:
        value = (value << 12) | phrase_label(part)
    return value.to_bytes(WIDTH, "big")


def encode_phrases(secret: str, master: bytes, render: Render) -> tuple[str, ...]:
    frame = encode_compact_secure_text_payload(secret, master, dense=True).frame
    data = xor_whiten(frame + bytes(-len(frame) % WIDTH), derive_keys(master).steganography)
    replies = []
    for i, block in enumerate(with_parity(data, WIDTH)):
        value = int.from_bytes(block, "big")
        reply = render(i, tuple((value >> shift) & 4095 for shift in (36, 24, 12, 0)))
        if read_row(reply) != block:
            raise InvalidCoverError
        replies.append(reply)
    return tuple(replies)


def _open(data: bytes, master: bytes) -> str:
    padded = xor_whiten(data, derive_keys(master).steganography)
    try:
        size = dense_frame_size(padded[:2])
        if len(padded) != size + (-size % WIDTH) or any(padded[size:]):
            raise InvalidCoverError
        return decode_compact_secure_text_payload(padded[:size], master, dense=True)
    except PayloadCodecError:
        raise InvalidCoverError from None


def decode_phrases(messages: tuple[str, ...], master: bytes, *, recover: bool = False) -> str:
    """No model, topic, row index, word list or previous session is required."""
    if not _MIN - int(recover) <= len(messages) <= _MAX:
        raise InvalidCoverError
    blocks = tuple(map(read_row, messages))
    try:
        return _open(restore_blocks(blocks, WIDTH), master)
    except ValueError:
        if not recover or len(blocks) >= _MAX:
            raise InvalidCoverError from None
    # XOR is independent of position, including the parity position.
    missing = restore_blocks((None, *blocks), WIDTH)[:WIDTH]
    matches = []
    for i in range(len(blocks) + 1):
        full = (*blocks[:i], missing, *blocks[i:])
        try:
            matches.append(_open(b"".join(full[:-1]), master))
        except InvalidCoverError:
            continue
    if len(matches) != 1:
        raise InvalidCoverError
    return matches[0]
