"""Authenticated cover v1. The length prefix and compact frame share a Range stream."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from lsteg.payload import (
    COMPACT_FIXED_OVERHEAD,
    MAX_SECRET_UTF8_BYTES,
    PayloadCodecError,
    decode_compact_secure_text_payload,
    derive_keys,
    encode_compact_secure_text_payload,
)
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
    source: OllamaCandidateSource, profile: CoverProfile, message: str, master_key: bytes
) -> bytes:
    """Produce a candidate. Verify with a fresh source before releasing it."""
    frame = encode_compact_secure_text_payload(message, master_key).frame
    key = derive_keys(master_key).steganography
    transport = xor_whiten(len(frame).to_bytes(_LENGTH_BYTES, "big") + frame, key)
    cover = hide_bytes_ollama(
        source,
        profile.prompt,
        profile.prefix,
        transport,
        stego_key=key,
        config=profile.config,
        max_steps=950,
        tail_steps=_TAIL_STEPS,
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
        size = int.from_bytes(xor_whiten(prefix, key), "big")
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
        frame = xor_whiten(transport, key)[_LENGTH_BYTES:]
        return decode_compact_secure_text_payload(frame, master_key)
    except (OllamaDirectCoverError, PayloadCodecError):
        raise InvalidCoverError from None
