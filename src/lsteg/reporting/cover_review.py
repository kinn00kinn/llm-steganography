"""Local review of already authenticated covers. No text is stored in the report."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CoverReview:
    characters: int
    repeated_windows: int
    balanced_quotes: bool
    complete_ending: bool

    @property
    def review_order(self) -> tuple[bool, int, int]:
        return (
            not (self.balanced_quotes and self.complete_ending),
            self.repeated_windows,
            self.characters,
        )


def review_cover(text: str) -> CoverReview:
    compact = text.replace("\n", "")
    windows = [compact[i : i + 8] for i in range(len(compact) - 7)]
    stack: list[str] = []
    pairs = {"「": "」", "『": "』", "（": "）"}  # noqa: RUF001
    for char in compact:
        if char in pairs:
            stack.append(pairs[char])
        elif char in pairs.values() and (not stack or stack.pop() != char):
            balanced = False
            break
    else:
        balanced = not stack
    return CoverReview(
        len(text),
        len(windows) - len(set(windows)),
        balanced,
        compact.rstrip("」』）").endswith(("。", "！", "？")),  # noqa: RUF001
    )
