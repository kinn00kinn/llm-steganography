"""Selection respects verification gates and reports losses without publishing drafts."""

from __future__ import annotations

import json

import pytest

from lsteg.local.selection import Progress, Trial, choose_chat
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError


def _trial(*messages: str) -> Trial:
    return (
        {
            "exact": True,
            "rejection_checks": 4,
            "outgoing": len(messages),
            "characters": sum(map(len, messages)),
        },
        messages,
        "sample",
    )


def test_fail_closed_then_rank_fewer_defects_and_characters() -> None:
    updates: list[str] = []

    def run(i: int, update: Progress) -> Trial:
        update("working")
        if i == 1:
            raise OllamaDirectCapacityError
        if i == 2:
            return (*_trial("嘘。")[:2], "other")
        if i == 3:
            metrics, messages, text = _trial("短い。")
            return dict(metrics, rejection_checks=3), messages, text
        if i == 4:
            return _trial("海へ。", "海へ。")
        if i == 5:
            return _trial("あした鎌倉に行こう。", "いいね。")
        if i == 6:
            return _trial("鎌倉へ。", "うん。")
        return _trial("ここへ。", "はい。")

    metrics, chosen, restored = choose_chat("sample", 7, run, updates.append, cast=False)
    assert len(updates) == 7 and "7 / 7" in updates[-1]
    assert metrics["selected"] == 6 and chosen == ("鎌倉へ。", "うん。")
    report = json.dumps(metrics, ensure_ascii=False)
    assert "capacity" in report and report.count("unverified") == 2
    assert all(word not in report for word in ("嘘", "鎌倉", "海へ", restored))


def test_ranking_requires_necessary_checks_and_a_positive_budget() -> None:
    with pytest.raises(InvalidCoverError):
        choose_chat("sample", 2, lambda *_: _trial("text"), print, cast=True)
    with pytest.raises(InvalidCoverError):
        choose_chat("other", 2, lambda *_: _trial("text"), print, cast=False)
    with pytest.raises(ValueError):
        choose_chat("x", 17, lambda *_: _trial("text"), print, cast=False)

    def capacity(i: int, progress: Progress) -> Trial:
        raise OllamaDirectCapacityError

    with pytest.raises(OllamaDirectCapacityError):
        choose_chat("x", 3, capacity, print, cast=False)
