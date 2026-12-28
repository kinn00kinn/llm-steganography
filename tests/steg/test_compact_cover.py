from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import replace

import pytest

from lsteg.model.ollama_api import OllamaLogprobResponse, OllamaRequestMetrics, OllamaTokenCandidate
from lsteg.payload import derive_keys, generate_master_key
from lsteg.steg.compact_cover import (
    MAX_COVER_BYTES,
    CoverProfile,
    InvalidCoverError,
    canonical_cover,
    decode_cover,
    encode_cover,
)
from lsteg.steg.ollama_direct import (
    OllamaDirectConfig,
    OllamaDirectDeterminismError,
    hide_bytes_ollama,
)
from lsteg.steg.whitening import xor_whiten

PROFILE = CoverProfile("fixture-v1", "prompt", "がくせい。\n", OllamaDirectConfig())


class Source:
    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()

    def next_token_candidates(self, raw_prompt: str, **options: object) -> OllamaLogprobResponse:
        self.calls[raw_prompt] += 1
        return OllamaLogprobResponse(
            tuple(
                OllamaTokenCandidate(c.encode(), c, -2.0)
                for c in "あいうえおかきくけこさしすせそ。"
            ),
            OllamaRequestMetrics(0, 0, 0, 0, 0, 0, 0),
        )


@pytest.mark.parametrize(
    "secret", ["", "e\u0301と日本語", "あ" * 100, "".join(chr(0x1F600 + i) for i in range(100))]
)
def test_one_pass_exact_restore_across_file_forms(secret: str) -> None:
    key = generate_master_key()
    data = encode_cover(Source(), PROFILE, secret, key)
    text = unicodedata.normalize("NFD", data.decode()).replace("\n", "\r\n")
    transformed = ("\ufeff" + text + "\r\n").encode()
    receiver = Source()
    assert decode_cover(receiver, PROFILE, transformed, key) == unicodedata.normalize("NFC", secret)
    assert set(receiver.calls.values()) == {PROFILE.config.stability_confirmations}
    assert canonical_cover(transformed) == data.decode()


def test_corrupt_truncated_wrong_key_and_unstable_source_fail_closed() -> None:
    key = generate_master_key()
    data = encode_cover(Source(), PROFILE, "試験", key)
    n = len(PROFILE.prefix.encode()) + 60
    # Keep the mutation in the alphabet, beyond the header.
    changed = "あ".encode() if data[n : n + 3] != "あ".encode() else "い".encode()
    for bad in [
        data[:n],
        data[:n] + changed + data[n + 3 :],
        data[:n] + data[n + 3 :],
        b"\xff",
        data[1:],
    ]:
        with pytest.raises(InvalidCoverError):
            decode_cover(Source(), PROFILE, bad, key)
    with pytest.raises(InvalidCoverError):
        decode_cover(Source(), PROFILE, data, generate_master_key())
    assert decode_cover(Source(), PROFILE, data + b" trailing text", key) == "試験"

    class Alternating(Source):
        def next_token_candidates(
            self, raw_prompt: str, **options: object
        ) -> OllamaLogprobResponse:
            result = super().next_token_candidates(raw_prompt, **options)
            if self.calls[raw_prompt] % 2:
                return replace(result, candidates=result.candidates[:-1])
            return result

    with pytest.raises(OllamaDirectDeterminismError):
        decode_cover(Alternating(), PROFILE, data, key)


@pytest.mark.parametrize("size", [0, 29, 431, 65535])
def test_reject_out_of_bounds_before_reading_body(size: int) -> None:
    key = generate_master_key()
    sk = derive_keys(key).steganography
    data = xor_whiten(size.to_bytes(2, "big") + bytes(64), sk)
    cover = hide_bytes_ollama(Source(), PROFILE.prompt, PROFILE.prefix, data, stego_key=sk)
    receiver = Source()
    with pytest.raises(InvalidCoverError):
        decode_cover(receiver, PROFILE, cover.text.encode(), key)
    assert len(receiver.calls) < cover.payload_steps


def test_cover_is_bounded_before_model_work() -> None:
    receiver = Source()
    with pytest.raises(InvalidCoverError):
        decode_cover(receiver, PROFILE, bytes(MAX_COVER_BYTES + 1), generate_master_key())
    assert not receiver.calls
    assert canonical_cover(b" a\rb \n") == " a\nb "
