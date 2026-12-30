"""Round-trip all public examples and compare transport bits without inference."""

from __future__ import annotations

import re
from pathlib import Path

from lsteg.payload import (
    decode_compact_secure_text_payload,
    encode_compact_secure_text_payload,
    generate_master_key,
    normalize_secret,
)
from lsteg.steg.compact_cover import transport_bits
from lsteg.steg.qwen3_chat import DENSE_PROFILE, PROFILE


def main() -> None:
    source = Path(__file__).resolve().parents[1] / "pages/chat.js"
    samples = re.findall(r'\{ label: (\d+), text: "([^"]+)" \}', source.read_text(encoding="utf-8"))
    if len(samples) != 6:
        raise ValueError("unexpected public sample list")
    print("label  actual  frames  v1_bits  v2_bits  saved")
    for label, text in samples:
        chunks = [normalize_secret(text[i : i + 100]) for i in range(0, len(text), 100)]
        totals = []
        for profile in (PROFILE, DENSE_PROFILE):
            total = 0
            restored = ""
            for chunk in chunks:
                key = generate_master_key()
                frame = encode_compact_secure_text_payload(chunk, key, dense=profile.dense).frame
                restored += decode_compact_secure_text_payload(frame, key, dense=profile.dense)
                bits = transport_bits(chunk, profile)
                if bits != 8 * (len(frame) + (0 if profile.dense else 2)):
                    raise ValueError("measurement drift")
                total += bits
            if restored != text:
                raise ValueError("round-trip mismatch")
            totals.append(total)
        old, new = totals
        print(f"{label:>5} {len(text):7} {len(chunks):7} {old:8} {new:8} {1 - new / old:6.1%}")


if __name__ == "__main__":
    main()
