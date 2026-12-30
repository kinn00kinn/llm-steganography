"""Authenticated covers. V1 prefixes length, dense v2 embeds it in the metadata."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from lsteg.payload import (
    COMPACT_FIXED_OVERHEAD,
    MAX_SECRET_UTF8_BYTES,
    PayloadCodecError,
    decode_compact_secure_text_payload,
    derive_keys,
    encode_compact_secure_text_payload,
)
from lsteg.payload.compact_crypto import compact_frame_size, dense_frame_size
from lsteg.steg.ollama_direct import (
    OllamaCandidateSource,
    OllamaDirectConfig,
    OllamaDirectCoverError,
    extract_bytes_ollama,
    hide_bytes_ollama,
)
from lsteg.steg.whitening import xor_whiten

COVER_REVISION = "compact-cover-v1"
_LENGTH_BYTES = 2
_TAIL_STEPS = 65
_MAX_FRAME = COMPACT_FIXED_OVERHEAD + MAX_SECRET_UTF8_BYTES
MAX_COVER_BYTES = 32_768


class InvalidCoverError(ValueError):
    """No authenticated message. Do not expose intermediate bytes or error details."""


@dataclass(frozen=True, slots=True)
class CoverProfile:
    revision: str
    prompt: str
    prefix: str
    config: OllamaDirectConfig
    verify_tail: bool = False
    dense: bool = False


def transport_bits(message: str, profile: CoverProfile) -> int:
    size = compact_frame_size(message, dense=profile.dense)
    return 8 * (size if profile.dense else size + _LENGTH_BYTES)


def canonical_cover(data: bytes) -> str:
    """Normalize storage differences only. Preserve interior whitespace and punctuation."""
    if len(data) > MAX_COVER_BYTES:
        raise InvalidCoverError
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InvalidCoverError from None
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text).rstrip("\n")


def encode_cover(
    source: OllamaCandidateSource,
    profile: CoverProfile,
    message: str,
    master_key: bytes,
    *,
    on_bits: Callable[[int, int], None] | None = None,
) -> bytes:
    """Produce a candidate. Verify with a fresh source before releasing it."""
    frame = encode_compact_secure_text_payload(message, master_key, dense=profile.dense).frame
    key = derive_keys(master_key).steganography
    prefix = b"" if profile.dense else len(frame).to_bytes(_LENGTH_BYTES, "big")
    transport = xor_whiten(prefix + frame, key)
    cover = hide_bytes_ollama(
        source,
        profile.prompt,
        profile.prefix,
        transport,
        stego_key=key,
        config=profile.config,
        max_steps=950,
        tail_steps=_TAIL_STEPS,
        on_bits=on_bits,
    )
    data = cover.text.encode("utf-8")
    if canonical_cover(data) != cover.text:
        raise InvalidCoverError
    return data


def decode_cover(
    source: OllamaCandidateSource, profile: CoverProfile, data: bytes, master_key: bytes
) -> str:
    """Read size and data in one pass, releasing plaintext only after AEAD verification."""
    key = derive_keys(master_key).steganography
    text = canonical_cover(data)

    def total_size(prefix: bytes) -> int:
        header = xor_whiten(prefix, key)
        if profile.dense:
            return dense_frame_size(header)
        size = int.from_bytes(header, "big")
        if not COMPACT_FIXED_OVERHEAD <= size <= _MAX_FRAME:
            raise InvalidCoverError
        return _LENGTH_BYTES + size

    try:
        transport = extract_bytes_ollama(
            source,
            profile.prompt,
            profile.prefix,
            text,
            _LENGTH_BYTES,
            stego_key=key,
            config=profile.config,
            total_size_from_prefix=total_size,
            verify_tail_steps=_TAIL_STEPS if profile.verify_tail else None,
        )
        raw = xor_whiten(transport, key)
        frame = raw if profile.dense else raw[_LENGTH_BYTES:]
        return decode_compact_secure_text_payload(frame, master_key, dense=profile.dense)
    except (OllamaDirectCoverError, PayloadCodecError):
        raise InvalidCoverError from None
