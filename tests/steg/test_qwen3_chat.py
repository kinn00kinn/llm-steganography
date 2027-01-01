from __future__ import annotations

import json
import unicodedata
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest

from lsteg.local import chat
from lsteg.local.assets import Assets
from lsteg.local.exchange import Receive, export_key, parse_request
from lsteg.model.ollama_api import OllamaLogprobResponse, OllamaRequestMetrics, OllamaTokenCandidate
from lsteg.payload import encode_compact_secure_text_payload, generate_master_key
from lsteg.payload.compact_crypto import (
    COMPACT_META_SIZE,
    COMPACT_NONCE_SIZE,
    EncodedCompactSecureTextPayload,
)
from lsteg.reporting.chat_robustness import check_chat
from lsteg.steg import compact_cover, open_chat, qwen3_chat
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.ollama_direct import OllamaDirectCapacityError
from lsteg.steg.qwen3_chat import (
    BRIEF_PROFILE,
    DENSE_PROFILE,
    FOCUSED_PROFILE,
    INCOMING,
    WIDE_PROFILE,
    _ChatSource,
    chat_profile,
    decode_chat,
    encode_chat,
)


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


@pytest.mark.parametrize("version", ["v3", "v4", "v5", "v6"])
def test_weighted_profiles_replay_skewed_candidates_and_check_tail(version: str) -> None:
    assert WIDE_PROFILE == replace(
        DENSE_PROFILE,
        revision="qwen3-kamakura-chat-v3",
        config=replace(DENSE_PROFILE.config, temperature=1.6),
    )
    key = generate_master_key()
    text = "来週はみんなで出かけよう" * 3
    counts: list[tuple[int, int]] = []
    messages = encode_chat(
        SkewedModel(),
        text,
        key,
        version=version,
        on_bits=lambda n, total: counts.append((n, total)),
    )
    done, target = counts[-1]
    assert done == target and target > 0
    assert all(limit == target and 0 <= n <= limit for n, limit in counts)
    assert counts == sorted(counts)
    assert decode_chat(SkewedModel(), messages, key, version=version) == text
    with pytest.raises(InvalidCoverError):
        decode_chat(SkewedModel(), messages, key, dense=True)
    with pytest.raises(InvalidCoverError):
        decode_chat(SkewedModel(), messages, generate_master_key(), version=version)
    for broken in (messages[:-1], messages[::-1], (*messages, "追加。")):
        with pytest.raises(InvalidCoverError):
            decode_chat(SkewedModel(), broken, key, version=version)


def test_v4_prompt_and_length_adjustment_are_opt_in() -> None:
    assert chat_profile(version="v4") == BRIEF_PROFILE
    assert BRIEF_PROFILE == replace(
        DENSE_PROFILE,
        revision="qwen3-kamakura-chat-v4",
        config=replace(DENSE_PROFILE.config, temperature=1.82),
    )
    assert chat_profile(wide=True) == chat_profile(version="v3")
    assert chat_profile(dense=True) == chat_profile(version="v2")
    with pytest.raises(ValueError):
        chat_profile(version="missing")
    with pytest.raises(ValueError):
        chat_profile(version="v4", dense=True)
    backend = ScriptedModel()
    prefix = "あ" * 8
    for brief, score in ((False, -1.0), (True, -1.8)):
        response = _ChatSource(
            backend, BRIEF_PROFILE if brief else DENSE_PROFILE
        ).next_token_candidates(prefix, top_logprobs=20, num_ctx=2048, keep_alive="30m")
        assert ("朝は鎌倉駅の東口か西口に集合" in backend.prompts[-1]) == brief
        assert len(response.candidates) == 16
        assert all(c.logprob == score for c in response.candidates)
    response = _ChatSource(backend, BRIEF_PROFILE).next_token_candidates(
        "", top_logprobs=20, num_ctx=2048, keep_alive="30m"
    )
    assert all(c.logprob == -1.0 for c in response.candidates)


def test_v5_downweights_long_tail_after_filtering() -> None:
    class TailModel(ScriptedModel):
        def next_token_candidates(
            self, raw_prompt: str, **options: object
        ) -> OllamaLogprobResponse:
            response = super().next_token_candidates(raw_prompt, **options)
            return replace(
                response,
                candidates=tuple(
                    replace(c, logprob=-2.0 - i) for i, c in enumerate(response.candidates)
                ),
            )

    backend = TailModel()
    response = _ChatSource(backend, FOCUSED_PROFILE).next_token_candidates(
        "", top_logprobs=20, num_ctx=2048, keep_alive="30m"
    )
    assert "人名を作らない" in backend.prompts[0]
    assert [c.logprob for c in response.candidates[:6]] == [-2, -3, -4, -5, -6, -11]


@pytest.mark.parametrize("version", ["v1", "v2", "v3", "v4", "v5", "v6"])
def test_chat_damage_report_replays_each_profile(version: str) -> None:
    key = generate_master_key()
    text = "明日は晴れ。"
    messages = encode_chat(ScriptedModel(), text, key, version=version)
    profile = chat_profile(version=version)
    report = check_chat(
        messages,
        key,
        lambda m, k, _: decode_chat(ScriptedModel(), m, k, version=version),
        lambda t: transport_bits(t, profile),
        lambda _: None,
        cast=False,
    )
    assert report["padding_bits"] is None and report["parity_bits"] == 0
    assert report["frame_bits"] == transport_bits(text, profile)
    assert report["passed"] == report["total"], report["counts"]


def test_open_chat_uses_only_sent_text_even_when_receiver_has_no_scenario(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = generate_master_key()
    text = "寄り道しよう。📚"
    sender = ScriptedModel()
    messages = open_chat.encode_open(sender, text, key)
    # A completely different incoming script, including no questions at all.
    monkeypatch.setattr(qwen3_chat, "INCOMING", ())
    monkeypatch.setattr(qwen3_chat, "_BRIEF_SYSTEM", "different private theme")
    reader = ScriptedModel()
    assert open_chat.decode_open(reader, messages, key) == text
    assert all("鎌倉" not in p and text not in p for p in sender.prompts + reader.prompts)
    assert messages[0] in "".join(reader.prompts)
    for damaged in (messages[:-1], messages[::-1], (messages[0] + messages[1], *messages[2:])):
        with pytest.raises(InvalidCoverError):
            open_chat.decode_open(ScriptedModel(), damaged, key)
    with pytest.raises(InvalidCoverError):
        open_chat.decode_open(ScriptedModel(), messages, generate_master_key())


def test_independent_chat_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the actual codec, changing only the model backend for CI."""
    prompts: list[str] = []
    nonces: list[bytes] = []
    score_inputs: list[str] = []
    original = encode_compact_secure_text_payload

    def encrypt(text: str, master: bytes, *, dense: bool) -> EncodedCompactSecureTextPayload:
        packet = original(text, master, dense=dense)
        assert dense and packet.normalized_text == "合図はが。"
        nonces.append(packet.frame[COMPACT_META_SIZE : COMPACT_META_SIZE + COMPACT_NONCE_SIZE])
        return packet

    def source(_: object) -> ScriptedModel:
        model = ScriptedModel()
        model.prompts = prompts
        return model

    def score(_: object, topic: str, rows: tuple[str, ...]) -> int:
        score_inputs.append(topic)
        return 80

    def no_legacy(*_: object) -> None:
        pytest.fail("unnecessary scenario data")

    monkeypatch.setattr(Assets, "prepare", lambda *_: None)
    monkeypatch.setattr(chat, "server", lambda *_: nullcontext(object()))
    monkeypatch.setattr(chat, "Qwen3Source", source)
    monkeypatch.setattr(chat, "judge", score)
    monkeypatch.setattr(compact_cover, "encode_compact_secure_text_payload", encrypt)
    monkeypatch.setattr(chat, "phrasebook", no_legacy)
    monkeypatch.setattr(chat, "candidate_versions", no_legacy)
    assets = Assets(tmp_path, tmp_path, tmp_path)
    master = generate_master_key()
    topic = "初めて行く場所の話"
    text = "合図はが。"
    request = dict(
        version="open", text="合図はか\u3099。", topic=topic, early=False, key=export_key(master)
    )
    job = parse_request("/encode", json.dumps(request).encode())
    result = chat.make_lab(assets).exchange(job, lambda _: None)
    assert len(set(nonces)) == len(nonces) == 4
    assert score_inputs == [topic] * 4
    assert result["restored"] == text and "key" not in result
    turns = result["turns"]
    assert isinstance(turns, list)
    messages = tuple(t[1] for t in turns)
    assert prompts
    assert all(topic not in p and text not in p for p in prompts)
    prompts.clear()
    received = chat.make_lab(assets).exchange(
        Receive("auto", messages, master, False), lambda _: None
    )
    assert received == {"version": "open", "restored": text}
    assert prompts and all(topic not in p and text not in p for p in prompts)
    assert len(score_inputs) == 4
