"""Reversible text storage for compact chat v2, independent of keys and models."""

from __future__ import annotations

import zlib

from lsteg.payload.codec import MAX_SECRET_UTF8_BYTES
from lsteg.payload.errors import MalformedPayloadError

# Shift_JIS two-byte leads stay intact. Assign other bytes to common Japanese
# characters. Escape original single-byte characters with FF.
_ALPHABET = (
    "".join(map(chr, range(0x3041, 0x3097)))
    + "".join(map(chr, range(0x30A1, 0x30FB)))
    + "ー。、！？「」"  # noqa: RUF001
)
_LEADS = frozenset((*range(0x81, 0xA0), *range(0xE0, 0xF0)))
_KANA = dict(zip(_ALPHABET, (i for i in range(255) if i not in _LEADS), strict=False))
_INVERSE = {v: k for k, v in _KANA.items()}


def _pack_kana(text: str) -> bytes:
    result = bytearray()
    for ch in text:
        if ch in _KANA:
            result.append(_KANA[ch])
        else:
            data = ch.encode("shift_jis")
            if len(data) == 1:
                result.append(255)
            result.extend(data)
    return bytes(result)


def _unpack_kana(data: bytes) -> str:
    chars = []
    i = 0
    while i < len(data):
        lead = data[i]
        i += 1
        if lead in _INVERSE:
            chars.append(_INVERSE[lead])
        elif i < len(data) and (lead == 255 or lead in _LEADS):
            token = data[i : i + 1] if lead == 255 else data[i - 1 : i + 1]
            chars.append(token.decode("shift_jis"))
            i += 1
        else:
            raise MalformedPayloadError("invalid kana stream")
    return "".join(chars)


def _decode(data: bytes, index: int) -> str:
    if index == 3:
        return _unpack_kana(data)
    return data.decode(("utf-8", "utf-16-le", "shift_jis")[index])


def choose_storage(text: str) -> tuple[int, bytes]:
    """Choose by length, then codec ID. Only accept exact reversible encodings."""
    choices = []
    for index, encoding in enumerate(("utf-8", "utf-16-le", "shift_jis", "kana")):
        try:
            data = _pack_kana(text) if index == 3 else text.encode(encoding)
            if _decode(data, index) != text:
                continue
        except UnicodeError:
            continue
        choices.append((index * 2, data))
        choices.append((index * 2 + 1, zlib.compress(data, level=9, wbits=-15)))
    return min(choices, key=lambda entry: (len(entry[1]), entry[0]))


def restore_storage(codec: int, data: bytes) -> str:
    if not 0 <= codec <= 7 or len(data) > MAX_SECRET_UTF8_BYTES:
        raise MalformedPayloadError("invalid chat storage")
    try:
        if codec & 1:
            stream = zlib.decompressobj(wbits=-15)
            data = stream.decompress(data, MAX_SECRET_UTF8_BYTES + 1)
            if len(data) > MAX_SECRET_UTF8_BYTES or not stream.eof or stream.unused_data:
                raise MalformedPayloadError("invalid compressed chat stream")
        return _decode(data, codec >> 1)
    except (UnicodeError, zlib.error) as exc:
        raise MalformedPayloadError("invalid chat encoding") from exc
