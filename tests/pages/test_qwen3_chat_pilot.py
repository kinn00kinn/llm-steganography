"""Only reviewed synthetic transcripts may appear in the static chat record."""

from __future__ import annotations

import re
import unicodedata
from hashlib import sha256
from pathlib import Path

from lsteg.payload import encode_compact_secure_text_payload, generate_master_key
from lsteg.steg.qwen3_chat import INCOMING

REVIEWED = (
    (6, 20, 399, "4efa505bf783be514339e47baa1e365b25e30786884ec72ad035e68ca70e492d"),
    (6, 24, 433, "5bf6792e34668b72e447a7daba344cf475c2250fb6dc7d7d108710390ac2c4f3"),
    (9, 22, 606, "3429c17a48ca1e8d24af07d7b5af9ec71fb8ace225b517e9e194bfad21a4cb20"),
)


def test_only_reviewed_messages_and_actual_counts_in_chat_record() -> None:
    root = Path(__file__).resolve().parents[2]
    html = (root / "records.html").read_text(encoding="utf-8")
    section = html.split('id="qwen3-chat"', 1)[1].split("</section>", 1)[0]
    assert "ブラウザでの再復号はできません" in section
    cards = section.split("<details")[1:]
    assert len(cards) == len(REVIEWED)
    for card, (size, count, length, digest) in zip(cards, REVIEWED, strict=True):
        incoming = re.findall(r'<p class="incoming">([^<]+)</p>', card)
        outgoing = re.findall(r'<p class="outgoing">([^<]+)</p>', card)
        assert tuple(incoming) == INCOMING[:count]
        assert len(outgoing) == count
        assert sum(len(unicodedata.normalize("NFC", line)) for line in outgoing) == length
        assert sha256("\n".join(outgoing).encode()).hexdigest() == digest
        assert f"{size}文字 → 送信{count}通・{length}字" in card
        sample = {6: "ゴイゴイスー", 9: "スーを差し上げます"}[size]
        assert f"復元した文「{sample}」" in card
        frame = encode_compact_secure_text_payload(sample, generate_master_key()).frame
        assert f"{(len(frame) + 2) * 8}ビット" in section
