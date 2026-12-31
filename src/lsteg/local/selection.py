"""Bounded best-of-N. Never include the plaintext, key or rejected text in a report."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable

from lsteg.reporting.chat_selection import Rank, rank_chat
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError

type Trial = tuple[dict[str, object], tuple[str, ...], str]
type Progress = Callable[[str], None]


def choose_chat(
    sample: str,
    attempts: int,
    trial: Callable[[int, Progress], Trial],
    progress: Progress,
    *,
    cast: bool,
) -> Trial:
    if not 1 <= attempts <= 16:
        raise ValueError("expected 1 to 16 attempts")
    start = time.perf_counter()
    selected: tuple[Rank, int, Trial] | None = None
    reports: list[dict[str, object]] = []
    for i in range(1, attempts + 1):

        def update(stage: str, number: int = i) -> None:
            progress(f"候補 {number} / {attempts}　{stage}")

        try:
            result = trial(i, update)
            metrics, messages, restored = result
            if (
                not messages
                or restored != sample
                or metrics.get("exact") is not True
                or metrics.get("rejection_checks") != 4
                or metrics.get("characters") != sum(map(len, messages))
                or metrics.get("outgoing") != len(messages)
                or (cast and metrics.get("recovered") != len(messages))
            ):
                raise InvalidCoverError
            score = rank_chat(messages, cast=cast)
        except OllamaDirectCapacityError:
            reports.append({"status": "capacity"})
        except (InvalidCoverError, OllamaDirectDeterminismError, subprocess.CalledProcessError):
            reports.append({"status": "unverified"})
        else:
            reports.append(
                {
                    "status": "verified",
                    "characters": score.characters,
                    "outgoing": len(messages),
                    "defects": score.defects,
                }
            )
            if selected is None or score < selected[0]:
                selected = (score, i, result)
    if selected is None:
        if all(report["status"] == "capacity" for report in reports):
            raise OllamaDirectCapacityError("all candidates exceeded capacity")
        raise InvalidCoverError
    _, index, (metrics, messages, restored) = selected
    return (
        dict(
            metrics,
            attempts=reports,
            selected=index,
            search_seconds=round(time.perf_counter() - start, 2),
        ),
        messages,
        restored,
    )
