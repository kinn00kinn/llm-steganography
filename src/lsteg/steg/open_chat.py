"""Open chat v1. Replay the transmitted text alone, with no incoming script."""

# ruff: noqa: RUF001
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
    OllamaDirectConfig,
    render_qwen25_raw_prompt,
)

PROFILE = CoverProfile(
    "open-qwen3-v1",
    "",
    "",
    OllamaDirectConfig(temperature=1.82, top_p=0.99, num_ctx=CONTEXT, new_weighting=ChatRate),
    dense=True,
    verify_tail=True,
)
_END = "。！？"
_BOUNDARY = re.compile(f"(?<=[{_END}])")


def _prompt(text: str) -> str:
    *history, partial = _BOUNDARY.split(text)
    return render_qwen25_raw_prompt(
        "友達同士の日本語のチャット。仲の良い友達に送る、口語で短く自然なメッセージを書く。",
        "自分が送った直近のメッセージに続けて、具体的な話を一文だけ送って。前置きは不要。"
        "句点・感嘆符・疑問符のどれかで終える。直近の送信内容："
        + ("".join(history[-4:]) or "まだなし。身近な話題から話し始める。")
        + " /no_think",
        assistant_prefix="<think>\n\n</think>\n\n" + partial,
    )


@dataclass(frozen=True, slots=True)
class _Source:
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
                replace(c, logprob=c.logprob - 0.8 * (len(c.token) - 1))
                for c in result.candidates
                if c.token
                and not any(ch in c.token for ch in "\n\r\t　「」")
                and not any(ch in c.token[:-1] for ch in _END)
                and not (start and c.token[0] in _END + "、")
            ),
        )


def validate_replies(messages: tuple[str, ...]) -> None:
    if not messages or any(
        not 2 <= len(m) <= 256 or m[-1] not in _END or any(c in _END + "\r\n" for c in m[:-1])
        for m in messages
    ):
        raise InvalidCoverError


def encode_open(
    source: OllamaCandidateSource,
    secret: str,
    master: bytes,
    *,
    on_bits: Callable[[int, int], None] | None = None,
) -> tuple[str, ...]:
    data = encode_cover(_Source(source), PROFILE, secret, master, on_bits=on_bits)
    messages = tuple(_BOUNDARY.split(canonical_cover(data))[:-1])
    validate_replies(messages)
    if "".join(messages).encode() != data:
        raise InvalidCoverError
    return messages


def decode_open(source: OllamaCandidateSource, messages: tuple[str, ...], master: bytes) -> str:
    validate_replies(messages)
    return decode_cover(_Source(source), PROFILE, "".join(messages).encode(), master)
