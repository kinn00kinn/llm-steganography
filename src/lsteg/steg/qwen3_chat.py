"""Qwen3 multi-turn pilot. One compact frame spans all outgoing messages."""

# ruff: noqa: RUF001  Japanese punctuation is part of the frozen chat script.

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from lsteg.model.ollama_api import OllamaLogprobResponse
from lsteg.model.qwen3_local import CONTEXT
from lsteg.steg.chat_rate import ChatRate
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
BRIEF_PROFILE = replace(
    DENSE_PROFILE,
    revision="qwen3-kamakura-chat-v4",
    config=replace(DENSE_PROFILE.config, temperature=1.82),
)
FOCUSED_PROFILE = replace(
    BRIEF_PROFILE,
    revision="qwen3-kamakura-chat-v5",
    config=replace(BRIEF_PROFILE.config, temperature=2.15),
)
ADAPTIVE_PROFILE = replace(
    BRIEF_PROFILE,
    revision="qwen3-kamakura-chat-v6",
    config=replace(BRIEF_PROFILE.config, new_weighting=ChatRate),
)
CHAT_PROFILES = {
    "v1": PROFILE,
    "v2": DENSE_PROFILE,
    "v3": WIDE_PROFILE,
    "v4": BRIEF_PROFILE,
    "v5": FOCUSED_PROFILE,
    "v6": ADAPTIVE_PROFILE,
}


def chat_profile(
    *, dense: bool = False, wide: bool = False, version: str | None = None
) -> CoverProfile:
    """Use one pinned profile on both sides. Preserve the original keyword arguments."""
    if version is None:
        if wide:
            return WIDE_PROFILE
        return DENSE_PROFILE if dense else PROFILE
    if dense or wide or version not in CHAT_PROFILES:
        raise ValueError("expected one supported chat version")
    return CHAT_PROFILES[version]


_SYSTEM = (
    "あなたは日本の大学生。仲のいい友達と二人で土曜に鎌倉に遊びに行く相談をしている。"
    "友達の質問に、自分の希望とその理由を合わせた20文字程度の一文で答えて。"
    "普段のチャットの自然なタメ口で、言い回しは毎回変えて。文末に句点を付ける。"
)
_BRIEF_CONTEXT = (
    "あなたは東京の大学生。土曜に友達と二人で鎌倉に行く相談中。"
    "朝は鎌倉駅の東口か西口に集合。小町通り、長谷寺、由比ヶ浜の周辺で遊ぶ。"
    "友達の今の質問に、具体的な希望や理由を入れて15〜20字の短い一文で直接答えて。"
)
_BRIEF_SYSTEM = (
    _BRIEF_CONTEXT
    + "親しい友達への自然な標準語のタメ口で、話し言葉を使う。文末は。か！か？で終える。"
)
_FOCUSED_SYSTEM = _BRIEF_CONTEXT + (
    "親しい友達への落ち着いた標準語のタメ口で話して。"
    "知らない店や地名、人名を作らない。文末には句点を付ける。"
)
_END = "。！？"
_BOUNDARY = re.compile(f"(?<=[{_END}])")
_MAX_LINE = 64


def _prompt(prefix: str, system: str) -> str:
    *history, partial = _BOUNDARY.split(prefix)
    turn = len(history)
    if turn >= len(INCOMING) or len(partial) >= _MAX_LINE:
        raise OllamaDirectCapacityError("chat budget exhausted")
    first = max(0, turn - 3)
    context = render_qwen25_raw_prompt(system, INCOMING[first] + " /no_think")
    for i in range(first, turn):
        context += (
            f"{history[i]}<|im_end|>\n<|im_start|>user\n{INCOMING[i + 1]} /no_think"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    return context + "<think>\n\n</think>\n\n" + partial


@dataclass(frozen=True, slots=True)
class _ChatSource:
    backend: OllamaCandidateSource
    profile: CoverProfile = PROFILE
    prompt_builder: Callable[[str], str] | None = None

    def next_token_candidates(
        self, raw_prompt: str, *, top_logprobs: int, num_ctx: int, keep_alive: str
    ) -> OllamaLogprobResponse:
        focused = self.profile is FOCUSED_PROFILE
        brief = self.profile is BRIEF_PROFILE or self.profile is ADAPTIVE_PROFILE
        system = _FOCUSED_SYSTEM if focused else _BRIEF_SYSTEM if brief else _SYSTEM
        result = self.backend.next_token_candidates(
            self.prompt_builder(raw_prompt) if self.prompt_builder else _prompt(raw_prompt, system),
            top_logprobs=top_logprobs,
            num_ctx=num_ctx,
            keep_alive=keep_alive,
        )
        start = not raw_prompt or raw_prompt[-1] in _END
        eligible = tuple(
            c
            for c in result.candidates
            if c.token
            and not any(ch in c.token for ch in "\n\r\t　「」")
            and not any(ch in c.token[:-1] for ch in _END)
            and not (start and c.token[0] in _END + "、")
        )
        if not eligible or not (brief or focused):
            return replace(result, candidates=eligible)
        best = max(c.logprob for c in eligible)
        weighted = []
        for c in eligible:
            score = c.logprob - 0.8 * (len(c.token) - 1)
            if focused:
                # Penalize only the part of the original gap beyond 4 nats.
                score -= 4.0 * max(0.0, best - c.logprob - 4.0)
            weighted.append(replace(c, logprob=score))
        return replace(result, candidates=tuple(weighted))


def validate_chat_replies(messages: tuple[str, ...]) -> None:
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
    version: str | None = None,
    on_bits: Callable[[int, int], None] | None = None,
) -> tuple[str, ...]:
    """Build a candidate with the shared incoming script. Verify before release."""
    profile = chat_profile(dense=dense, wide=wide, version=version)
    data = encode_cover(
        _ChatSource(source, profile),
        profile,
        message,
        master_key,
        on_bits=on_bits,
    )
    messages = tuple(_BOUNDARY.split(canonical_cover(data))[:-1])
    validate_chat_replies(messages)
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
    version: str | None = None,
) -> str:
    """Reconstruct each turn from the ordered outgoing messages and pinned script."""
    validate_chat_replies(messages)
    profile = chat_profile(dense=dense, wide=wide, version=version)
    return decode_cover(
        _ChatSource(source, profile),
        profile,
        "".join(messages).encode(),
        master_key,
    )
