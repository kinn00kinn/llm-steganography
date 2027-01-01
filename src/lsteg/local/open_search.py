"""Bounded search. Verification uses only serialized replies and a shared key."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from lsteg.local.selection import Progress, Trial
from lsteg.local.transcript import lines, parse_lines, verify_rejections
from lsteg.payload import normalize_secret
from lsteg.payload.compact_crypto import compact_frame_size
from lsteg.reporting.chat_selection import rank_chat
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError
from lsteg.steg.phrase_chat import REVISION

LIMITS = (1, 4, 16, 64, 256)
type Messages = tuple[str, ...]
type Propose = Callable[[str, bytes, int], tuple[Messages, int]]
type Read = Callable[[Messages, bytes, bool], str]


@dataclass(frozen=True, slots=True)
class Search:
    attempts: int = 16
    early: bool = True

    def __post_init__(self) -> None:
        if (
            type(self.attempts) is not int
            or self.attempts not in LIMITS
            or type(self.early) is not bool
        ):
            raise ValueError("invalid search settings")


def search(
    secret: str,
    master: bytes,
    revision: str,
    propose: Propose,
    read: Read,
    progress: Progress,
    options: Search,
    *,
    rating: Callable[[Messages], int] | None = None,
) -> Trial:
    start = time.perf_counter()
    secret = normalize_secret(secret)
    repair = revision == REVISION
    best: tuple[tuple[int, ...], int, Messages, str] | None = None
    records: list[dict[str, object]] = []
    for i in range(1, options.attempts + 1):
        progress(f"候補 {i} / {options.attempts} を生成・検証中")
        try:
            replies, score = propose(secret, master, i)
            rows = parse_lines(lines(replies))
            if len(rows) < 2:
                raise InvalidCoverError
            restored = read(rows, master, False)
            if restored != secret:
                raise InvalidCoverError
            if repair:
                for j in range(len(rows)):
                    if read(rows[:j] + rows[j + 1 :], master, True) != secret:
                        raise InvalidCoverError
            if rating is not None:
                score = rating(rows)
            rank = rank_chat(rows, cast=False)
            repeats = 0
            if repair:
                words = [w[:4] for r in rows for w in r.split("、")]
                repeats = len(words) - len(set(words))
            defects = rank.defects + repeats
            order = (rank.over_budget, defects, rank.cost - score, rank.characters, -score)
            if best is None or order < best[0]:
                best = (order, i, rows, restored)
            records.append(
                dict(
                    status="verified",
                    characters=rank.characters,
                    outgoing=len(rows),
                    defects=defects,
                    score=score,
                )
            )
        except OllamaDirectCapacityError:
            records.append({"status": "capacity"})
        except (InvalidCoverError, OllamaDirectDeterminismError):
            records.append({"status": "unverified"})
        records[-1]["elapsed"] = round(time.perf_counter() - start, 4)
        if best:
            records[-1]["best"] = best[1]
        if best and best[1] == i and options.early and best[0][:2] == (0, 0):
            enough = (
                score >= 60 or (score == 0 and rank.characters * 2 <= 41 * len(rows))
                if repair
                else score >= 80
            )
            if enough:
                break
    if best is None:
        if all(r["status"] == "capacity" for r in records):
            raise OllamaDirectCapacityError("no complete chat")
        raise InvalidCoverError
    _, selected, messages, restored = best
    progress("採用案の別鍵・欠落・順序・編集を確認中")
    checks = verify_rejections(lambda m, k: read(m, k, False), messages, master, edit=True)
    elapsed = round(time.perf_counter() - start, 3)
    return (
        dict(
            profile=revision,
            bits=compact_frame_size(secret, dense=True) * 8,
            sample_characters=len(secret),
            exact=True,
            characters=sum(map(len, messages)),
            outgoing=len(messages),
            recovered=len(messages) if repair else 0,
            rejection_checks=checks,
            attempts=records,
            selected=selected,
            limit=options.attempts,
            search_seconds=elapsed,
        ),
        messages,
        restored,
    )
