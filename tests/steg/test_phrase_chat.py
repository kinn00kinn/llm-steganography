"""No cast, topic or model arguments are available to the receiver."""

from __future__ import annotations

import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pytest

from lsteg.local.open_search import Search, search
from lsteg.local.open_sender import name_pool
from lsteg.payload import generate_master_key
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError
from lsteg.steg.phrase_chat import REVISION, decode_phrases, encode_phrases, phrase_label


def read(m: tuple[str, ...], k: bytes, repair: bool) -> str:
    return decode_phrases(m, k, recover=repair)


@pytest.fixture(scope="module")
def words() -> dict[int, str]:
    # An unrelated, sender-defined vocabulary. The receiver never receives it.
    lookup: dict[int, str] = {}
    for i in range(100_000):
        word = f"候補{i}号"
        lookup.setdefault(phrase_label(word), word)
        if len(lookup) == 4096:
            return lookup
    raise AssertionError


def test_new_sender_vocabulary_and_all_loss_positions(words: dict[int, str]) -> None:
    key = generate_master_key()
    expected = "合流は改札前。\n📚"

    def render(i: int, labels: tuple[int, ...]) -> str:
        return "、".join(words[x] for x in labels)

    replies = encode_phrases(expected, key, render)
    assert decode_phrases(replies, key) == expected
    assert encode_phrases(expected, key, render) != replies
    for i in range(len(replies)):
        missing = replies[:i] + replies[i + 1 :]
        assert read(missing, key, True) == expected
        with pytest.raises(InvalidCoverError):
            read(missing, key, False)
    for a, b in combinations(range(len(replies)), 2):
        with pytest.raises(InvalidCoverError):
            read(tuple(x for i, x in enumerate(replies) if i not in (a, b)), key, True)
    with pytest.raises(InvalidCoverError):
        read(replies, generate_master_key(), True)
    for changed in (
        "",
        "x",
        "あ" + replies[0],
        replies[0] + "\n",
        replies[0] + "\u200b",
        replies[0].replace("、", "", 1),
    ):
        with pytest.raises(InvalidCoverError):
            read((changed, *replies[1:]), key, True)
    with pytest.raises(InvalidCoverError):
        encode_phrases(expected, key, lambda *_: "incomplete")


def test_fresh_reader_without_scenarios(words: dict[int, str], tmp_path: Path) -> None:
    key = generate_master_key()
    replies = encode_phrases("テスト", key, lambda _, labels: "、".join(words[v] for v in labels))
    # Only the two wire values enter the isolated process. Block all legacy
    # chat and sender modules before importing either independent decoder.
    script = """
import json
import sys
for name in ("steg.cast_script", "steg.cast_chat", "steg.fixed_chat", "steg.qwen3_chat",
             "local.open_sender", "local.samples"):
    sys.modules["lsteg." + name] = None
from lsteg.local.transcript import parse_lines
from lsteg.steg.phrase_chat import decode_phrases
from lsteg.steg.open_chat import decode_open
text, key = json.load(sys.stdin)
print(json.dumps(decode_phrases(parse_lines(text),bytes.fromhex(key))))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        input=json.dumps(["\n".join(replies), key.hex()]),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == "テスト"


def test_selection_checks_before_ranking_and_stops_early() -> None:
    key = generate_master_key()
    pool = name_pool(None, "", lambda _: None)

    def propose(secret: str, k: bytes, i: int) -> tuple[tuple[str, ...], int]:
        if i == 1:
            raise OllamaDirectCapacityError
        if i == 2:
            return pool.propose("wrong", k, i)[0], 100
        return pool.propose(secret, k, i)[0], 90

    report, rows, text = search(
        "集合", key, REVISION, propose, read, lambda _: None, Search(64, True)
    )
    assert read(rows, key, False) == text == "集合"
    records = report["attempts"]
    assert isinstance(records, list) and 3 <= len(records) < 64
    assert records[0]["status"] == "capacity" and records[1]["status"] == "unverified"
    assert report["selected"] == len(records)
    assert report["recovered"] == len(rows)
    assert report["rejection_checks"] == 4
    with pytest.raises(InvalidCoverError):
        search(
            "集合",
            key,
            REVISION,
            lambda *_: (("bad", "data"), 100),
            read,
            lambda _: None,
            Search(1),
        )


def test_prefix_measurements_and_no_model_control(words: dict[int, str]) -> None:
    key = generate_master_key()

    def proposal(secret: str, master: bytes, i: int) -> tuple[tuple[str, ...], int]:
        return encode_phrases(
            secret, master, lambda _, labels: "、".join(words[x] for x in labels)
        ), 0

    report, rows, text = search(
        "か\u3099", key, REVISION, proposal, read, lambda _: None, Search(4, False)
    )
    assert text == "が" and decode_phrases(rows, key) == text
    records = report["attempts"]
    assert isinstance(records, list) and len(records) == 4
    assert all(r["status"] == "verified" for r in records)
    assert records[-1]["best"] == report["selected"]
