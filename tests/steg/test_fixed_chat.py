"""Dense-frame control, deterministic feedback and transcript boundaries."""

from __future__ import annotations

from decimal import localcontext
from pathlib import Path

import pytest

from lsteg.coding import FrequencyTable
from lsteg.local.fixed import fixed_trial
from lsteg.local.samples import SAMPLES
from lsteg.local.transcript import lines, parse_lines, verify_rejections
from lsteg.payload import generate_master_key
from lsteg.steg.chat_rate import ChatRate
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.fixed_chat import decode_fixed, encode_fixed, phrasebook
from lsteg.steg.qwen3_chat import ADAPTIVE_PROFILE, BRIEF_PROFILE

VOCAB = Path(__file__).resolve().parents[2] / "pages/data/chat-v1.json"


def test_v6_state_depends_only_on_confirmed_integer_counts() -> None:
    factory = ADAPTIVE_PROFILE.config.new_weighting
    assert factory and BRIEF_PROFILE.config.new_weighting is None
    table = FrequencyTable([18432, 9216, 5120])
    tokens = [b"a", b"bb", "あいう".encode()]
    expected = [(17288, 9541, 5939), (17324, 9533, 5911), (17360, 9524, 5884)]
    for precision in (7, 28):
        with localcontext() as ctx:
            ctx.prec = precision
            adjust = factory()
            assert [adjust(tokens, table).frequencies for _ in range(3)] == expected
    with pytest.raises(ValueError):
        ChatRate()(tokens[:-1], table)


@pytest.mark.parametrize("text", [*SAMPLES.values(), "", "e\u0301", "🍋" * 100])
def test_dense_control_round_trip(text: str) -> None:
    import unicodedata

    key = generate_master_key()
    rows = phrasebook(VOCAB.read_bytes())
    msg = encode_fixed(rows, text, key)
    assert len(msg) == (transport_bits(text, ADAPTIVE_PROFILE) + 15) // 16
    received = parse_lines(lines(msg).replace("\n", "\r\n") + "\r\n")
    fresh = phrasebook(VOCAB.read_bytes())
    assert decode_fixed(fresh, received, key) == unicodedata.normalize("NFC", text)
    assert (
        verify_rejections(lambda seq, k: decode_fixed(fresh, seq, k), received, key, edit=True) == 4
    )
    for bad in ((*msg, msg[0]), (msg[0] + msg[1], *msg[2:]), (msg[0] + " ", *msg[1:])):
        with pytest.raises(InvalidCoverError):
            decode_fixed(fresh, bad, key)


def test_odd_frame_rejects_a_different_valid_final_phrase() -> None:
    # 41 bytes plus a checked pad byte. Change just the last two padding bits.
    key = generate_master_key()
    rows = phrasebook(VOCAB.read_bytes())
    messages = encode_fixed(rows, SAMPLES["9"], key)
    last = rows[(len(messages) - 1) % len(rows)]
    match = last.pattern.fullmatch(messages[-1])
    assert match is not None
    parts = list(match.groups())
    parts[-1] = next(w for w in last.choices[-1] if w != parts[-1])
    with pytest.raises(InvalidCoverError):
        decode_fixed(rows, (*messages[:-1], "".join(parts)), key)


def test_local_control_and_line_protocol() -> None:
    result = fixed_trial(VOCAB, SAMPLES["48"])
    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["bits"] == 656 and metrics["outgoing"] == 41
    assert metrics["exact"] and metrics["rejection_checks"] == 4
    with pytest.raises(ValueError):
        phrasebook(VOCAB.read_bytes() + b" ")
    assert parse_lines("行こう。いいね\n次。") == ("行こう。いいね", "次。")
    for text in ("", "\n", "a\n\n", "a\rb", "a\n \nb", "\nb"):
        with pytest.raises(InvalidCoverError):
            parse_lines(text)
    with pytest.raises(InvalidCoverError):
        lines(("a\nb",))
    with pytest.raises(InvalidCoverError):
        verify_rejections(lambda messages, k: "", ("a", "b"), generate_master_key(), edit=True)
