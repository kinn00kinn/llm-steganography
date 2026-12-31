"""Verify independent cast-chat candidates before exposing any reply."""

from __future__ import annotations

import time
from collections.abc import Callable

from lsteg.local.selection import Progress, Trial, choose_chat
from lsteg.local.transcript import lines, parse_lines, verify_rejections
from lsteg.payload import generate_master_key, normalize_secret
from lsteg.steg.cast_chat import REVISION, Role, decode_cast, encode_cast, rows_for
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.qwen3_chat import ADAPTIVE_PROFILE, PROFILE

type Build = Callable[[int, Progress], tuple[Role, ...]]


def verify_cast(tables: tuple[Role, ...], transcript: str, key: bytes, sample: str) -> Trial:
    messages = parse_lines(transcript)
    restored = decode_cast(tables, messages, key)
    if restored != sample:
        raise InvalidCoverError
    checks = verify_rejections(
        lambda text, k: decode_cast(tables, text, k), messages, key, edit=True
    )
    # No index, original message count or sender table goes to the recovery decoder.
    for j in range(len(messages)):
        reduced = messages[:j] + messages[j + 1 :]
        if decode_cast(tables, reduced, key, recover=True) != sample:
            raise InvalidCoverError
    try:
        decode_cast(tables, messages[2:], key, recover=True)
    except InvalidCoverError:
        pass
    else:
        raise InvalidCoverError
    return (
        {
            "profile": REVISION,
            "bits": transport_bits(sample, ADAPTIVE_PROFILE),
            "baseline_bits": transport_bits(sample, PROFILE),
            "sample_characters": len(sample),
            "exact": True,
            "characters": sum(map(len, messages)),
            "outgoing": len(messages),
            "recovered": len(messages),
            "rejection_checks": checks,
        },
        messages,
        restored,
    )


def cast_batch(
    build: Build,
    sample: str,
    progress: Progress,
    *,
    attempts: int = 8,
    master: bytes | None = None,
) -> Trial:
    if not 1 <= attempts <= 16:
        raise ValueError("expected 1 to 16 attempts")
    start = time.perf_counter()
    sample = normalize_secret(sample)
    progress("送信側で Qwen3 を起動中")
    sender = build(rows_for(sample), progress)
    candidates = []
    for _ in range(attempts):
        key = generate_master_key() if master is None else master
        candidates.append((lines(encode_cast(sender, sample, key)), key))
    generated = time.perf_counter()
    progress("受信側で Qwen3 を再起動中")
    receiver = build(len(parse_lines(candidates[0][0])), progress)

    def check(i: int, update: Progress) -> Trial:
        update("復号と、各返信を1通ずつ抜いた場合の復元を確認中")
        text, key = candidates[i - 1]
        return verify_cast(receiver, text, key, sample)

    metrics, messages, restored = choose_chat(sample, attempts, check, progress, cast=True)
    end = time.perf_counter()
    metrics.update(
        sender_seconds=round(generated - start, 2),
        receiver_seconds=round(end - generated, 2),
        search_seconds=round(end - start, 2),
    )
    return metrics, messages, restored
