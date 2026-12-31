"""Rank authenticated transcripts only. No model scores or payload information."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from lsteg.reporting.cover_review import review_cover
from lsteg.steg.cast_chat import parse_reply


@dataclass(frozen=True, order=True)
class Rank:
    over_budget: int
    defects: int
    cost: int
    characters: int


def rank_chat(messages: tuple[str, ...], *, cast: bool) -> Rank:
    text = "".join(messages)
    review = review_cover(text)
    defects = review.repeated_windows + int(not review.balanced_quotes)
    if cast:
        parsed = [parse_reply(m) for m in messages]
        names = [row[i] + row[i + 1] for row in parsed for i in range(0, 8, 2)]
        defects += len(names) - len(set(names))
        endings = [row[-1] for row in parsed]
    else:
        endings = [m[-3:] for m in messages]
    defects += sum(a == b for a, b in pairwise(endings))
    n = review.characters
    return Rank(max(0, n - 500), defects, n + 2 * len(messages), n)
