import pytest

from lsteg.payload.compact_crypto import (
    COMPACT_FIXED_OVERHEAD,
    decode_compact_secure_text_payload,
    encode_compact_secure_text_payload,
)
from lsteg.payload.errors import AuthenticationError, PayloadCodecError
from lsteg.payload.keys import generate_master_key


def test_compact_payload_round_trip_short_japanese() -> None:
    key = generate_master_key()
    encoded = encode_compact_secure_text_payload("確認", key)
    assert decode_compact_secure_text_payload(encoded.frame, key) == "確認"
    assert len(encoded.frame) == COMPACT_FIXED_OVERHEAD + len("確認".encode())


def test_compact_payload_round_trip_compressed_japanese() -> None:
    key = generate_master_key()
    text = "研究室で昼食について友人と話した。" * 8
    encoded = encode_compact_secure_text_payload(text[:100], key)
    assert decode_compact_secure_text_payload(encoded.frame, key) == text[:100]
    assert encoded.metrics.compressed


def test_compact_payload_wrong_key_fails_authentication() -> None:
    encoded = encode_compact_secure_text_payload("確認", generate_master_key())
    with pytest.raises(AuthenticationError):
        decode_compact_secure_text_payload(encoded.frame, generate_master_key())


def test_compact_metadata_is_authenticated() -> None:
    key = generate_master_key()
    encoded = encode_compact_secure_text_payload("確認", key)
    tampered = bytes([encoded.frame[0], encoded.frame[1] ^ 1]) + encoded.frame[2:]
    with pytest.raises((AuthenticationError, ValueError)):
        decode_compact_secure_text_payload(tampered, key)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("text", ["📚", "会議は明日です。\n" * 10, "A" * 100])
def test_damaged_frame_never_returns_text(text: str, dense: bool) -> None:
    key = generate_master_key()
    frame = encode_compact_secure_text_payload(text, key, dense=dense).frame
    assert decode_compact_secure_text_payload(frame, key, dense=dense) == text
    with pytest.raises(AuthenticationError):
        decode_compact_secure_text_payload(frame, generate_master_key(), dense=dense)
    for end in range(len(frame)):
        with pytest.raises(PayloadCodecError):
            decode_compact_secure_text_payload(frame[:end], key, dense=dense)
    for extra in (b"\0", b"\r\n", frame):
        with pytest.raises(PayloadCodecError):
            decode_compact_secure_text_payload(frame + extra, key, dense=dense)
    # Cover metadata, nonce, ciphertext and tag using the same public decode API.
    for i, value in enumerate(frame):
        changed = frame[:i] + bytes([value ^ 1]) + frame[i + 1 :]
        with pytest.raises(PayloadCodecError):
            decode_compact_secure_text_payload(changed, key, dense=dense)
