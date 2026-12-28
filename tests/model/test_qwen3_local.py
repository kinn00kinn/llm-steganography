from __future__ import annotations

import http.client

import pytest

from lsteg.model.errors import ModelArtifactError
from lsteg.model.qwen3_local import CONTEXT, Qwen3Source


def response(*pieces: bytes) -> dict[str, object]:
    rows = [{"id": i, "bytes": list(piece), "logprob": -1.25} for i, piece in enumerate(pieces)]
    return {"completion_probabilities": [{"top_logprobs": rows}]}


class Fixture(Qwen3Source):
    def __init__(self, *responses: dict[str, object]) -> None:
        super().__init__(http.client.HTTPConnection("127.0.0.1"))
        self.responses = iter(responses)
        self.seen: list[tuple[str, dict[str, object]]] = []

    def _post(self, path: str, body: dict[str, object]) -> dict[str, object]:
        self.calls += 1
        self.seen.append((path, body))
        return next(self.responses)


def test_only_join_valid_japanese_continuations() -> None:
    kanji = "験".encode()
    source = Fixture(
        {},
        response(kanji[:2], b"", b"x", "あ".encode()),
        {"tokens": [42]},
        response(kanji[2:], b"X"),
    )
    result = source.next_token_candidates("実", top_logprobs=20, num_ctx=CONTEXT, keep_alive="1m")
    assert [(item.token, item.logprob) for item in result.candidates] == [
        ("験", -2.5),
        ("あ", -1.25),
    ]
    assert source.seen[0][1]["cache_prompt"] is False
    assert source.seen[1][1]["n_predict"] == 4
    assert source.seen[2][0] == "/tokenize"
    assert source.seen[3][1]["prompt"] == [42, 0]
    assert result.metrics.request_count == 4


@pytest.mark.parametrize(
    "bad",
    [
        {},
        response(),
        {
            "completion_probabilities": [
                {"top_logprobs": [{"id": 0, "logprob": -1, "bytes": [999]}]}
            ]
        },
    ],
)
def test_missing_or_invalid_scores_abort(bad: dict[str, object]) -> None:
    with pytest.raises(ModelArtifactError):
        Fixture(bad, bad).next_token_candidates(
            "実", top_logprobs=20, num_ctx=CONTEXT, keep_alive="1m"
        )
