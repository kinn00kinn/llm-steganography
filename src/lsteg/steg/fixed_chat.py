"""Fixed phrase control for the local dense chat experiment. No inference."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from lsteg.coding import FrequencyTable, map_bytes_to_symbols, recover_bytes_from_symbols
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
from lsteg.steg.mapping import keyed_candidate_permutation
from lsteg.steg.whitening import xor_whiten

REVISION = "fixed-chat-dense-v1"
VOCABULARY = "924ac365156ffc04bd9fdef6f665f8d05e2ffe19aba636652eb0ed530b38479c"
_TABLE = FrequencyTable.uniform(4)
_MAX_LINES = (COMPACT_FIXED_OVERHEAD + MAX_SECRET_UTF8_BYTES + 1) // 2


@dataclass(frozen=True)
class PhraseRow:
    question: str
    choices: tuple[tuple[str, ...], ...]
    pattern: re.Pattern[str]


def phrasebook(raw: bytes) -> tuple[PhraseRow, ...]:
    if hashlib.sha256(raw).hexdigest() != VOCABULARY:
        raise ValueError("unexpected phrasebook revision")
    rows = []
    for question, *slots in json.loads(raw):
        choices = tuple(tuple(slot.split("|")) for slot in slots)
        pattern = "".join("(" + "|".join(map(re.escape, slot)) + ")" for slot in choices)
        rows.append(PhraseRow(question, choices, re.compile(pattern)))
    return tuple(rows)


def _order(key: bytes, position: int) -> list[int]:
    order, _ = keyed_candidate_permutation(
        range(4), _TABLE, stego_key=key, position=position, context_token_ids=()
    )
    return order


def encode_fixed(rows: tuple[PhraseRow, ...], secret: str, master: bytes) -> tuple[str, ...]:
    frame = encode_compact_secure_text_payload(secret, master, dense=True).frame
    key = derive_keys(master).steganography
    # A phrase always consumes two bytes. Check the sole optional pad byte on receipt.
    padded = frame + bytes(len(frame) % 2)
    symbols = map_bytes_to_symbols(xor_whiten(padded, key), _TABLE)
    messages = []
    for i in range(len(padded) // 2):
        row = rows[i % len(rows)]
        parts = []
        for j, slot in enumerate(row.choices):
            pos = i * 8 + j
            parts.append(slot[_order(key, pos)[symbols[pos]]])
        messages.append("".join(parts))
    return tuple(messages)


def decode_fixed(rows: tuple[PhraseRow, ...], messages: tuple[str, ...], master: bytes) -> str:
    if not 1 <= len(messages) <= _MAX_LINES:
        raise InvalidCoverError
    key = derive_keys(master).steganography
    symbols: list[int] = []
    for i, message in enumerate(messages):
        row = rows[i % len(rows)]
        match = row.pattern.fullmatch(message)
        if not match:
            raise InvalidCoverError
        for slot, word in zip(row.choices, match.groups(), strict=True):
            symbols.append(_order(key, len(symbols)).index(slot.index(word)))
    padded = xor_whiten(recover_bytes_from_symbols(symbols, 2 * len(messages), _TABLE), key)
    try:
        size = dense_frame_size(padded[:2])
        if len(padded) != size + size % 2 or padded[size:] != bytes(size % 2):
            raise InvalidCoverError
        return decode_compact_secure_text_payload(padded[:size], master, dense=True)
    except PayloadCodecError:
        raise InvalidCoverError from None
