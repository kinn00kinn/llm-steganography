"""Pinned Qwen3 GGUF adapter for the loopback llama.cpp completion API."""

from __future__ import annotations

import http.client
import json
import math
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass

from lsteg.model.errors import ModelArtifactError
from lsteg.model.ollama_api import (
    OllamaLogprobResponse,
    OllamaRequestMetrics,
    OllamaTokenCandidate,
)

GGUF_SHA256 = "6da140c19a3625dc4e98e57a2d87cab5b5613854402f1f389def4540037541ab"
LLAMA_REVISION = "51eae8cfc"
CONTEXT = 2048
_JAPANESE = re.compile(r"[一-鿿ぁ-ヿ々。、？！「」『』（）…〜ー０-９0-9\n　]+")  # noqa: RUF001


@dataclass(frozen=True, slots=True)
class _Row:
    token_id: int
    raw: bytes
    score: float


def _ids(value: object) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or not all(type(item) is int and 0 <= item < 2**31 for item in value)
    ):
        raise ModelArtifactError("invalid llama.cpp token array")
    return value


def _rows(data: dict[str, object]) -> Iterator[_Row]:
    predictions = data.get("completion_probabilities")
    if not isinstance(predictions, list) or not predictions or not isinstance(predictions[0], dict):
        raise ModelArtifactError("missing completion probabilities")
    entries = predictions[0].get("top_logprobs")
    if not isinstance(entries, list) or not 1 <= len(entries) <= 96:
        raise ModelArtifactError("invalid top_logprobs")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ModelArtifactError("invalid candidate")
        token_id, score = entry.get("id"), entry.get("logprob")
        if (
            type(token_id) is not int
            or token_id < 0
            or not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
        ):
            raise ModelArtifactError("invalid candidate metadata")
        # Control tokens may have an empty surface. Keep their rank for the
        # split-token cutoff, but never admit them to the visible alphabet.
        if entry.get("bytes") == []:
            yield _Row(token_id, b"", score)
            continue
        octets = _ids(entry.get("bytes"))
        if max(octets) > 255:
            raise ModelArtifactError("invalid UTF-8 octets")
        yield _Row(token_id, bytes(octets), score)


class Qwen3Source:
    """One fresh instance per traversal. Never share scores across traversals."""

    def __init__(self, connection: http.client.HTTPConnection) -> None:
        self.connection = connection
        self.calls = 0

    def _post(self, path: str, body: dict[str, object]) -> dict[str, object]:
        self.connection.request(
            "POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        response = self.connection.getresponse()
        raw = response.read()
        self.calls += 1
        if response.status != 200:
            raise ModelArtifactError(f"llama.cpp returned HTTP {response.status}")
        result = json.loads(raw)
        if not isinstance(result, dict) or result.get("truncated"):
            raise ModelArtifactError("invalid or truncated llama.cpp response")
        return result

    def _query(self, prompt: str | list[int]) -> Iterator[_Row]:
        # Force a printable sampled token. Only the pre-sampling distribution is used.
        for count in (1, 4):
            result = self._post(
                "/completion",
                {
                    "prompt": prompt,
                    "n_predict": count,
                    "ignore_eos": True,
                    "temperature": 0,
                    "logit_bias": [[11, 100.0]],
                    "top_k": 0,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "seed": 0,
                    "n_probs": 96,
                    "cache_prompt": self.calls > 0,
                    "return_tokens": True,
                },
            )
            if result.get("completion_probabilities"):
                return _rows(result)
        raise ModelArtifactError("no completion probabilities")

    def _candidates(self, prompt: str) -> Iterator[OllamaTokenCandidate]:
        ids = None
        for rank, row in enumerate(self._query(prompt)):
            try:
                text = row.raw.decode("utf-8")
            except UnicodeDecodeError as error:
                # Join likely split characters without accepting replacement text.
                if rank >= 4 or error.reason != "unexpected end of data" or row.score <= -4:
                    continue
                if ids is None:
                    tokens = self._post(
                        "/tokenize", {"content": prompt, "add_special": True, "parse_special": True}
                    )
                    ids = _ids(tokens.get("tokens"))
                for following in self._query([*ids, row.token_id]):
                    combined = row.raw + following.raw
                    try:
                        joined = combined.decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    if _JAPANESE.fullmatch(joined):
                        yield OllamaTokenCandidate(combined, joined, row.score + following.score)
                continue
            if _JAPANESE.fullmatch(text):
                yield OllamaTokenCandidate(row.raw, text, row.score)

    def next_token_candidates(
        self, raw_prompt: str, *, top_logprobs: int, num_ctx: int, keep_alive: str
    ) -> OllamaLogprobResponse:
        if num_ctx != CONTEXT or top_logprobs != 20:
            raise ValueError("unsupported Qwen3 v1 channel configuration")
        started = time.perf_counter()
        before = self.calls
        candidates = tuple(self._candidates(raw_prompt))
        return OllamaLogprobResponse(
            candidates,
            OllamaRequestMetrics(
                time.perf_counter() - started, 0, 0, 0, 0, 0, 0, self.calls - before
            ),
        )
