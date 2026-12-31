"""Run an in-memory control using the same synthetic examples as Qwen3."""

from __future__ import annotations

import time
from pathlib import Path

from lsteg.local.transcript import lines, parse_lines, verify_rejections
from lsteg.payload import generate_master_key
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.fixed_chat import REVISION, decode_fixed, encode_fixed, phrasebook
from lsteg.steg.qwen3_chat import ADAPTIVE_PROFILE, PROFILE


def fixed_trial(path: Path, secret: str, *, master: bytes | None = None) -> dict[str, object]:
    key = generate_master_key() if master is None else master
    start = time.perf_counter()
    book = phrasebook(path.read_bytes())
    messages = encode_fixed(book, secret, key)
    transcript = lines(messages)
    generated = time.perf_counter()
    received = parse_lines(transcript)
    receiver = phrasebook(path.read_bytes())
    restored = decode_fixed(receiver, received, key)
    if restored != secret:
        raise InvalidCoverError
    checks = verify_rejections(
        lambda text, k: decode_fixed(receiver, text, k), received, key, edit=True
    )
    elapsed = time.perf_counter() - generated
    return {
        "metrics": {
            "profile": REVISION,
            "bits": transport_bits(secret, ADAPTIVE_PROFILE),
            "baseline_bits": transport_bits(secret, PROFILE),
            "sample_characters": len(secret),
            "exact": True,
            "outgoing": len(messages),
            "characters": sum(map(len, messages)),
            "rejection_checks": checks,
            "sender_seconds": round(generated - start, 4),
            "receiver_seconds": round(elapsed, 4),
        },
        "restored": restored,
        "turns": [(book[i % len(book)].question, msg) for i, msg in enumerate(messages)],
    }
