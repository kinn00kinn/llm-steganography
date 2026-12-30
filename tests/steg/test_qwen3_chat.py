from __future__ import annotations

import unicodedata
from dataclasses import replace

import pytest

from lsteg.model.ollama_api import OllamaLogprobResponse, OllamaRequestMetrics, OllamaTokenCandidate
from lsteg.payload import generate_master_key
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError
from lsteg.steg.qwen3_chat import DENSE_PROFILE, INCOMING, WIDE_PROFILE, decode_chat, encode_chat


class ScriptedModel:
    def __init__(self, *, endless: bool = False) -> None:
        self.prompts: list[str] = []
        self.endless = endless

    def next_token_candidates(self, raw_prompt: str, **options: object) -> OllamaLogprobResponse:
        self.prompts.append(raw_prompt)
        partial = raw_prompt.split("</think>\n\n")[-1]
        end = len(partial) == 8 and not self.endless
        candidates = [c + ("。" if end else "") for c in "あいうえおかきくけこさしすせそた"]
        candidates.extend(["\n", "途中。次", "「"])
        return OllamaLogprobResponse(
            tuple(OllamaTokenCandidate(c.encode(), c, -1.0) for c in candidates),
            OllamaRequestMetrics(0, 0, 0, 0, 0, 0, 0),
        )


@pytest.mark.parametrize("secret", ["ゴイゴイスー", "e\u0301です", ""])
@pytest.mark.parametrize("dense", [False, True])
def test_conversation_round_trip_and_context_replay(secret: str, dense: bool) -> None:
    key = generate_master_key()
    sender, receiver = ScriptedModel(), ScriptedModel()
    messages = encode_chat(sender, secret, key, dense=dense)
    assert len(messages) > 4 and all(len(m) == 10 for m in messages)
    assert decode_chat(receiver, messages, key, dense=dense) == unicodedata.normalize("NFC", secret)
    with pytest.raises(InvalidCoverError):
        decode_chat(ScriptedModel(), messages, key, dense=not dense)
    assert sender.prompts == receiver.prompts
    assert INCOMING[0] in sender.prompts[0]
    assert INCOMING[1] not in sender.prompts[0]
    assert messages[0] in next(p for p in sender.prompts if INCOMING[1] in p)
    assert INCOMING[0] not in next(p for p in sender.prompts if INCOMING[4] in p)
    if secret:
        assert all(secret not in prompt for prompt in sender.prompts)


@pytest.mark.parametrize("dense", [False, True])
def test_order_loss_boundaries_and_tail_are_checked(dense: bool) -> None:
    key = generate_master_key()
    messages = encode_chat(ScriptedModel(), "テスト", key, dense=dense)
    altered_end = messages[-1][:-2] + "ん。"
    for bad in (
        (),
        (messages[0] + messages[1], *messages[2:]),
        (messages[0][:-1], *messages[1:]),
        messages[1:],
        messages[::-1],
        messages[:-1],
        (*messages, "追加。"),
        (*messages[:-1], altered_end),
    ):
        with pytest.raises(InvalidCoverError):
            decode_chat(ScriptedModel(), bad, key, dense=dense)
    with pytest.raises(InvalidCoverError):
        decode_chat(ScriptedModel(), messages, generate_master_key(), dense=dense)


def test_unterminated_reply_stops_generation() -> None:
    with pytest.raises(OllamaDirectCapacityError):
        encode_chat(ScriptedModel(endless=True), "テスト", generate_master_key())


class SkewedModel(ScriptedModel):
    def next_token_candidates(self, raw_prompt: str, **options: object) -> OllamaLogprobResponse:
        response = super().next_token_candidates(raw_prompt, **options)
        return replace(
            response,
            candidates=tuple(
                replace(c, logprob=-1.0 - i * 0.2) for i, c in enumerate(response.candidates)
            ),
        )


def test_v3_replays_skewed_candidates_and_checks_tail() -> None:
    assert WIDE_PROFILE == replace(
        DENSE_PROFILE,
        revision="qwen3-kamakura-chat-v3",
        config=replace(DENSE_PROFILE.config, temperature=1.6),
    )
    key = generate_master_key()
    text = "来週はみんなで出かけよう" * 3
    counts: list[tuple[int, int]] = []
    messages = encode_chat(
        SkewedModel(), text, key, wide=True, on_bits=lambda n, total: counts.append((n, total))
    )
    done, target = counts[-1]
    assert done == target and target > 0
    assert all(limit == target and 0 <= n <= limit for n, limit in counts)
    assert counts == sorted(counts)
    assert decode_chat(SkewedModel(), messages, key, wide=True) == text
    with pytest.raises(InvalidCoverError):
        decode_chat(SkewedModel(), messages, key, dense=True)
    with pytest.raises(InvalidCoverError):
        decode_chat(SkewedModel(), messages, generate_master_key(), wide=True)
    for broken in (messages[:-1], messages[::-1], (*messages, "追加。")):
        with pytest.raises(InvalidCoverError):
            decode_chat(SkewedModel(), broken, key, wide=True)
