"""Check a complete, authenticated conversation. Reports contain counts only."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations

from lsteg.payload import generate_master_key
from lsteg.steg.cast_chat import WIDTH, parse_reply
from lsteg.steg.cast_script import PATTERNS
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.fixed_chat import PhraseRow
from lsteg.steg.phrase_chat import WIDTH as PHRASE_WIDTH

type Messages = tuple[str, ...]
type Reader = Callable[[Messages, bytes, bool], str]


@dataclass(frozen=True, slots=True)
class Case:
    group: str
    messages: Messages
    recover: bool = False
    expect_match: bool = False


def _replace_word(text: str, row: PhraseRow | None, phrases: bool) -> str:
    if phrases:
        parts_list = text.split("、")
        parts_list[-1] = parts_list[-1] + "かな"
        return "、".join(parts_list)
    if row is not None:
        match = row.pattern.fullmatch(text)
        if not match:
            raise InvalidCoverError
        parts = list(match.groups())
        parts[-1] = next(x for x in row.choices[-1] if x != parts[-1])
        return "".join(parts)
    parts_cast = parse_reply(text)
    pattern = next(p for p in PATTERNS if p != parts_cast[-1])
    return pattern.format("、".join(parts_cast[i] + parts_cast[i + 1] for i in range(0, 8, 2)))


def variations(
    messages: Messages, *, cast: bool, phrases: bool = False, book: tuple[PhraseRow, ...] = ()
) -> Iterator[Case]:
    n = len(messages)
    if n < 2:
        raise InvalidCoverError
    probes = sorted({0, n // 2, n - 1})
    cast = cast or phrases
    travel = not cast and not book
    # Each Kamakura decode requires a new model traversal.
    for i in probes if travel else range(n):
        before, line, after = messages[:i], messages[i], messages[i + 1 :]
        removed = before + after
        yield Case("loss", removed)
        if cast:
            yield Case("repair", removed, True, True)
        if not travel:
            alternative = _replace_word(line, book[i % len(book)] if book else None, phrases)
            yield Case("alternative", (*before, alternative, *after), cast)
        if i in probes:
            yield Case("duplicate", (*before, line, line, *after), cast)
            yield Case("edit", (*before, "※" + line[1:], *after), cast)
            yield Case("edit", (*before, line[:-1], *after), cast)
            if cast:
                # Combine a valid spelling change with loss of a different line.
                changed = [*before, _replace_word(line, None, phrases), *after]
                del changed[(i + 1) % n]
                yield Case("mixed", tuple(changed), True)
    pairs = combinations(range(n) if cast else probes, 2)
    for left, right in pairs:
        yield Case(
            "double", tuple(w for i, w in enumerate(messages) if i not in (left, right)), cast
        )
    for i in sorted({0, (n - 1) // 2, n - 2}):
        a, b = messages[i : i + 2]
        prefix, suffix = messages[:i], messages[i + 2 :]
        if a != b:
            yield Case("order", (*prefix, b, a, *suffix), cast)
        yield Case("boundary", (*prefix, a + b, *suffix), cast)
    if messages != messages[::-1]:
        yield Case("order", messages[::-1], cast)
    first, *rest = messages
    yield Case("boundary", (first[:1], first[1:], *rest), cast)
    for word in (" " + first, first + "\u3000", first[:1] + "\u200b" + first[1:], "12:34 " + first):
        yield Case("format", (word, *rest), cast)
    yield Case("key", messages, cast)


def check_chat(
    messages: Messages,
    master: bytes,
    read: Reader,
    frame_bits: Callable[[str], int],
    progress: Callable[[str], None],
    *,
    cast: bool,
    phrases: bool = False,
    book: tuple[PhraseRow, ...] = (),
) -> dict[str, object]:
    """Require an intact baseline. Any unexpected acceptance fails, even of the same text."""
    baseline = read(messages, master, False)
    cases = list(variations(messages, cast=cast, phrases=phrases, book=book))
    counts: dict[str, list[int]] = {}
    for i, case in enumerate(cases, 1):
        progress(f"耐性テスト {i} / {len(cases)}")
        key = generate_master_key() if case.group == "key" else master
        try:
            restored = read(case.messages, key, case.recover)
        except InvalidCoverError:
            passed = not case.expect_match
        else:
            passed = case.expect_match and restored == baseline
        score = counts.setdefault(case.group, [0, 0])
        score[0] += int(passed)
        score[1] += 1
    bits = frame_bits(baseline)
    parity = PHRASE_WIDTH * 8 if phrases else WIDTH * 8 if cast else 0
    width = parity or (16 if book else 0)
    padding = (len(messages) * width - parity - bits) if width else None
    if padding is not None and not 0 <= padding < width:
        raise InvalidCoverError
    return {
        "counts": counts,
        "total": len(cases),
        "passed": sum(c[0] for c in counts.values()),
        "frame_bits": bits,
        "padding_bits": padding,
        "parity_bits": parity,
        "parity_characters": len(messages[-1]) if parity else 0,
        "characters": sum(map(len, messages)),
        "outgoing": len(messages),
    }
