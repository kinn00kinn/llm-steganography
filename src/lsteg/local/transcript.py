"""One outgoing message per line. Never infer a boundary by splitting a phrase."""

from __future__ import annotations

from collections.abc import Callable

from lsteg.payload import generate_master_key
from lsteg.steg.compact_cover import InvalidCoverError


def lines(messages: tuple[str, ...]) -> str:
    if not messages or any(
        not m.strip() or "\r" in m or "\n" in m or len(m) > 256 for m in messages
    ):
        raise InvalidCoverError
    return "\n".join(messages)


def parse_lines(text: str) -> tuple[str, ...]:
    messages = tuple(text.replace("\r\n", "\n").removesuffix("\n").split("\n"))
    lines(messages)
    return messages


def verify_rejections(
    decode: Callable[[tuple[str, ...], bytes], str],
    messages: tuple[str, ...],
    key: bytes,
    *,
    edit: bool,
) -> int:
    if len(messages) < 2 or messages[0] == messages[1]:
        raise InvalidCoverError
    cases = [
        (generate_master_key(), messages),
        (key, messages[:-1]),
        (key, (messages[1], messages[0], *messages[2:])),
    ]
    if edit:
        first = "あ" if not messages[0].startswith("あ") else "い"
        cases.append((key, (first + messages[0][1:], *messages[1:])))
    for test_key, text in cases:
        try:
            decode(text, test_key)
        except InvalidCoverError:
            continue
        raise InvalidCoverError
    return len(cases)
