"""End-to-end carrier tests with fresh deterministic model adapters."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from itertools import combinations

import pytest

from lsteg.coding.erasure import parity, restore_blocks, with_parity
from lsteg.local.cast import cast_batch
from lsteg.local.samples import SAMPLES
from lsteg.local.selection import Progress
from lsteg.local.transcript import lines, parse_lines
from lsteg.model.ollama_api import OllamaLogprobResponse, OllamaRequestMetrics, OllamaTokenCandidate
from lsteg.payload import generate_master_key
from lsteg.payload.compact_crypto import compact_frame_size
from lsteg.reporting.chat_robustness import check_chat
from lsteg.steg.cast_chat import (
    Role,
    cast_tables,
    decode_cast,
    encode_cast,
    parse_reply,
    rows_for,
)
from lsteg.steg.cast_script import GIVEN, PATTERNS, ROLES, SURNAMES
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError


class Predictor:
    def __init__(self, *, unstable: bool = False, empty: bool = False) -> None:
        self.queries: list[str] = []
        self.unstable = unstable
        self.empty = empty

    def next_token_candidates(self, raw_prompt: str, **_: object) -> OllamaLogprobResponse:
        self.queries.append(raw_prompt)
        chars = sorted({v[0] for v in (*SURNAMES, *GIVEN["男"], *GIVEN["女"])})
        if self.unstable and len(self.queries) % 2:
            chars.reverse()
        return OllamaLogprobResponse(
            ()
            if self.empty
            else tuple(OllamaTokenCandidate(c.encode(), c, -1.0 - i) for i, c in enumerate(chars)),
            OllamaRequestMetrics(0, 0, 0, 0, 0, 0, 0),
        )


def test_erasure_layer_is_systematic_and_checks_parity() -> None:
    data = bytes(range(42))
    blocks = with_parity(data, 7)
    assert parity(blocks) == bytes(7)
    for i in range(len(blocks)):
        assert restore_blocks((*blocks[:i], None, *blocks[i + 1 :]), 7) == data
    for broken in ((None, None), (b"a", b"b"), (b"a", b"bb")):
        with pytest.raises(ValueError):
            restore_blocks(broken, 1)
    with pytest.raises(ValueError):
        with_parity(b"abc", 2)
    with pytest.raises(ValueError):
        parity(())


def test_pinned_vocabulary_and_unambiguous_patterns() -> None:
    for vocab in (SURNAMES, *GIVEN.values()):
        assert len(set(vocab)) == len(vocab)
        assert all(len(word) == 2 for word in vocab)
    assert len(ROLES) == 24 and len(set(PATTERNS)) == 16
    for p in PATTERNS:
        assert parse_reply(p.format("、".join(["青山葉月"] * 4))) == (*["青山", "葉月"] * 4, p)
    spec = json.dumps([SURNAMES, GIVEN, ROLES, PATTERNS])
    assert (
        hashlib.sha256(spec.encode()).hexdigest()
        == "11147b96bab5863050e1b1cc5db2552cbe14327a57f89e833a01f192dfbede53"
    )


@pytest.mark.parametrize("secret", ["", "e\u0301・☕", SAMPLES["48"], SAMPLES["100"]])
def test_authenticated_recovery_without_loss_index(secret: str) -> None:
    key = generate_master_key()
    sender, receiver = Predictor(), Predictor()
    n = rows_for(secret)
    a = cast_tables(sender, n)
    rows = parse_lines(lines(encode_cast(a, secret, key)).replace("\n", "\r\n"))
    b = cast_tables(receiver, len(rows))
    assert sender.queries == receiver.queries and n == len(rows)
    if secret:
        assert all(secret not in p for p in sender.queries)
    expected = unicodedata.normalize("NFC", secret)
    assert decode_cast(b, rows, key) == expected
    assert decode_cast(b, rows, key, recover=True) == expected
    for i in range(n):
        missing = rows[:i] + rows[i + 1 :]
        with pytest.raises(InvalidCoverError):
            decode_cast(b, missing, key)
        assert decode_cast(b, missing, key, recover=True) == expected
    if secret == SAMPLES["100"]:
        assert n == 20 and 400 <= sum(map(len, rows)) <= 500


def test_loss_repair_never_accepts_an_edit_or_two_erasures() -> None:
    tables = cast_tables(Predictor(), 12)
    key = generate_master_key()
    rows = encode_cast(tables, SAMPLES["6"], key)
    for i, j in combinations(range(len(rows)), 2):
        with pytest.raises(InvalidCoverError):
            decode_cast(
                tables, tuple(r for k, r in enumerate(rows) if k not in (i, j)), key, recover=True
            )
    with pytest.raises(InvalidCoverError):
        decode_cast(tables, rows[1:], generate_master_key(), recover=True)
    parts = parse_reply(rows[0])
    replacement = next(p for p in PATTERNS if p != parts[-1])
    changed = replacement.format("、".join(parts[i] + parts[i + 1] for i in range(0, 8, 2)))
    for bad in (
        (changed, *rows[1:]),
        (changed, *rows[2:]),
        rows[::-1],
        (*rows, rows[0]),
        (rows[0] + rows[1], *rows[2:]),
        ("", *rows[1:]),
        (),
    ):
        with pytest.raises(InvalidCoverError):
            decode_cast(tables, bad, key, recover=True)


def test_profile_does_not_fall_back_to_a_fixed_table() -> None:
    with pytest.raises(OllamaDirectDeterminismError):
        cast_tables(Predictor(unstable=True), 7)
    with pytest.raises(OllamaDirectCapacityError):
        cast_tables(Predictor(empty=True), 7)
    with pytest.raises(OllamaDirectCapacityError):
        rows_for("".join(chr(0x1F300 + i) for i in range(100)))


def test_full_selection_uses_separate_models_and_does_not_log_keys() -> None:
    builds: list[Predictor] = []

    def build(n: int, progress: Progress) -> tuple[Role, ...]:
        builds.append(Predictor())
        return cast_tables(builds[-1], n)

    secret = SAMPLES["9"]
    master = generate_master_key()
    metrics, replies, restored = cast_batch(
        build, secret, lambda _: None, attempts=3, master=master
    )
    assert len(builds) == 2
    assert metrics["recovered"] == len(replies) and metrics["rejection_checks"] == 4
    assert (
        decode_cast(cast_tables(Predictor(), len(replies)), replies, master) == restored == secret
    )
    assert not any(
        s in json.dumps(metrics, ensure_ascii=False) for s in (secret, master.hex(), *replies)
    )


@pytest.mark.parametrize("text", ["A", "明日の18時に駅前で。📚\n集合。"])
def test_report_exercises_all_erasures_and_valid_word_changes(text: str) -> None:
    key = generate_master_key()
    messages = encode_cast(cast_tables(Predictor(), rows_for(text)), text, key)
    n = len(messages)
    receiver = cast_tables(Predictor(), n + 1)
    report = check_chat(
        messages,
        key,
        lambda m, k, r: decode_cast(receiver, m, k, recover=r),
        lambda t: 8 * compact_frame_size(t, dense=True),
        lambda _: None,
        cast=True,
    )
    counts = report["counts"]
    assert isinstance(counts, dict)
    for kind in ("loss", "repair", "alternative"):
        assert counts[kind] == [n, n]
    pairs = n * (n - 1) // 2
    assert counts["double"] == [pairs, pairs]
    assert counts["mixed"] == [3, 3]
    assert report["total"] == report["passed"]
    assert report["parity_bits"] == 56
    assert report["parity_characters"] == len(messages[-1])
    assert report["padding_bits"] == (n - 1) * 56 - 8 * compact_frame_size(text, dense=True)


def test_report_marks_false_acceptance_and_inexact_recovery_as_failures() -> None:
    key = generate_master_key()
    messages = encode_cast(cast_tables(Predictor(), 8), "a", key)

    def broken_reader(rows: tuple[str, ...], master: bytes, repair: bool) -> str:
        return "wrong" if repair and len(rows) < len(messages) else "a"

    report = check_chat(messages, key, broken_reader, lambda _: 31 * 8, lambda _: None, cast=True)
    assert report["passed"] == 0
    assert report["total"]
