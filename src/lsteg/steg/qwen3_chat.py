"""Qwen3 multi-turn pilot. One compact frame spans all outgoing messages."""

# ruff: noqa: RUF001  Japanese punctuation is part of the frozen chat script.

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from lsteg.model.ollama_api import OllamaLogprobResponse
from lsteg.model.qwen3_local import CONTEXT
from lsteg.steg.compact_cover import (
    CoverProfile,
    InvalidCoverError,
    canonical_cover,
    decode_cover,
    encode_cover,
)
from lsteg.steg.ollama_direct import (
    OllamaCandidateSource,
    OllamaDirectCapacityError,
    OllamaDirectConfig,
    render_qwen25_raw_prompt,
)

# These are stimuli, never candidate replies or message contents.
INCOMING = (
    "土曜日、鎌倉に遊びに行かない？",
    "朝は何時ごろにする？",
    "鎌倉駅ならどこで落ち合おうか？",
    "着いたら最初にどこ行きたい？",
    "そこってどんなところ？",
    "歩くなら何か持ってくものある？",
    "途中で食べ歩きもしたいな、何食べたい？",
    "お昼は何系がいい？",
    "お店は予約しとく？",
    "午後は海の方にも行けるかな？",
    "海までは何で行こう？",
    "海辺で何したい？",
    "そういえば写真撮るの好きだったよね、何撮る？",
    "カメラ持ってくの？",
    "休憩するならどんなカフェがいい？",
    "甘いものだったら何が好き？",
    "夕方はどの辺にいたい？",
    "帰りにお土産も見たいね、何買う？",
    "家族の分も買ってく？",
    "晩ごはんは向こうで食べる？",
    "帰りは何時くらいがいい？",
    "ちなみに雨降ったらどうする？",
    "雨の日でも行けるところ知ってる？",
    "服装どうしようかな、何着てく？",
    "靴はスニーカーでいいかな？",
    "予算はどれくらい考えとけばいい？",
    "現金も必要かな？",
    "前に鎌倉行ったのっていつ？",
    "その時は誰と行ったの？",
    "何が一番印象に残ってる？",
    "他にも行ってみたい場所ある？",
    "次に行くならどの季節がいいかな？",
    "そういえば朝ごはんは食べてく？",
    "当日は起きたら連絡する？",
    "じゃあ前日にもう一度天気見ようか？",
    "他に決めときたいことある？",
)
PROFILE = CoverProfile(
    "qwen3-kamakura-chat-v1",
    "",
    "",
    OllamaDirectConfig(temperature=1.21, top_p=0.99, num_ctx=CONTEXT),
    verify_tail=True,
)
DENSE_PROFILE = replace(PROFILE, revision="qwen3-kamakura-chat-v2", dense=True)
WIDE_PROFILE = replace(
    DENSE_PROFILE,
    revision="qwen3-kamakura-chat-v3",
    config=replace(DENSE_PROFILE.config, temperature=1.60),
)


def chat_profile(*, dense: bool, wide: bool) -> CoverProfile:
    """V3 keeps the v2 frame. Only the candidate weighting temperature changes."""
    if wide:
        return WIDE_PROFILE
    return DENSE_PROFILE if dense else PROFILE


_SYSTEM = (
    "あなたは日本の大学生。仲のいい友達と二人で土曜に鎌倉に遊びに行く相談をしている。"
    "友達の質問に、自分の希望とその理由を合わせた20文字程度の一文で答えて。"
    "普段のチャットの自然なタメ口で、言い回しは毎回変えて。文末に句点を付ける。"
)
_END = "。！？"
_BOUNDARY = re.compile(f"(?<=[{_END}])")
_MAX_LINE = 64


def _prompt(prefix: str) -> str:
    *history, partial = _BOUNDARY.split(prefix)
    turn = len(history)
    if turn >= len(INCOMING) or len(partial) >= _MAX_LINE:
        raise OllamaDirectCapacityError("chat budget exhausted")
    first = max(0, turn - 3)
    context = render_qwen25_raw_prompt(_SYSTEM, INCOMING[first] + " /no_think")
    for i in range(first, turn):
        context += (
            f"{history[i]}<|im_end|>\n<|im_start|>user\n{INCOMING[i + 1]} /no_think"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    return context + "<think>\n\n</think>\n\n" + partial


@dataclass(frozen=True, slots=True)
class _ChatSource:
    backend: OllamaCandidateSource

    def next_token_candidates(
        self, raw_prompt: str, *, top_logprobs: int, num_ctx: int, keep_alive: str
    ) -> OllamaLogprobResponse:
        result = self.backend.next_token_candidates(
            _prompt(raw_prompt), top_logprobs=top_logprobs, num_ctx=num_ctx, keep_alive=keep_alive
        )
        start = not raw_prompt or raw_prompt[-1] in _END
        return replace(
            result,
            candidates=tuple(
                c
                for c in result.candidates
                if c.token
                and not any(ch in c.token for ch in "\n\r\t　「」")
                and not any(ch in c.token[:-1] for ch in _END)
                and not (start and c.token[0] in _END + "、")
            ),
        )


def _validate(messages: tuple[str, ...]) -> None:
    if not 1 <= len(messages) <= len(INCOMING):
        raise InvalidCoverError
    for message in messages:
        if not 2 <= len(message) <= _MAX_LINE or message[-1] not in _END:
            raise InvalidCoverError
        if any(ch in message[:-1] for ch in _END + "\r\n"):
            raise InvalidCoverError


def encode_chat(
    source: OllamaCandidateSource,
    message: str,
    master_key: bytes,
    *,
    dense: bool = False,
    wide: bool = False,
    on_bits: Callable[[int, int], None] | None = None,
) -> tuple[str, ...]:
    """Build a candidate with the shared incoming script. Verify before release."""
    data = encode_cover(
        _ChatSource(source),
        chat_profile(dense=dense, wide=wide),
        message,
        master_key,
        on_bits=on_bits,
    )
    messages = tuple(_BOUNDARY.split(canonical_cover(data))[:-1])
    _validate(messages)
    if "".join(messages).encode() != data:
        raise InvalidCoverError
    return messages


def decode_chat(
    source: OllamaCandidateSource,
    messages: tuple[str, ...],
    master_key: bytes,
    *,
    dense: bool = False,
    wide: bool = False,
) -> str:
    """Reconstruct each turn from the ordered outgoing messages and pinned script."""
    _validate(messages)
    return decode_cover(
        _ChatSource(source),
        chat_profile(dense=dense, wide=wide),
        "".join(messages).encode(),
        master_key,
    )
