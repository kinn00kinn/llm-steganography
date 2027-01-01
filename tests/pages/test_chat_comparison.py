"""Validate the three matched runs and the one allowlisted example per channel."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path

from lsteg.local.samples import SAMPLES
from lsteg.steg.compact_cover import transport_bits
from lsteg.steg.fixed_chat import phrasebook
from lsteg.steg.qwen3_chat import ADAPTIVE_PROFILE, INCOMING

ROOT = Path(__file__).resolve().parents[2]
PIN = "0641bf6a9d90b50d2cba3430e8a69cde3e2ea91f7be5f0f5f5b5005d86a9e033"


def test_public_metrics_and_example_are_consistent() -> None:
    raw = (ROOT / "pages/data/chat-comparison.json").read_bytes()
    assert sha256(raw).hexdigest() == PIN
    data = json.loads(raw)
    rows = data["trials"]
    assert [r["sample"] for r in rows] == ["48", "37", "19", "6", "9", "48", "37", "100", "tail"]
    book = phrasebook((ROOT / "pages/data/chat-v1.json").read_bytes())
    assert data["questions"]["fixed"] == [r.question for r in book]
    assert data["questions"]["model"] == list(INCOMING)
    for i, row in enumerate(rows):
        text = SAMPLES[row["sample"]]
        assert row["text"] == text
        assert row["trial"] == (2 if i in {5, 6} else 1)
        assert row["browser"]["bits"] == 8 * (30 + len(text.encode()))
        assert row["fixed"]["bits"] == row["v6"]["bits"] == transport_bits(text, ADAPTIVE_PROFILE)
        for mode in ("browser", "fixed", "v6"):
            entry = row[mode]
            assert entry["seconds"] > 0
            if mode == "v6" and row["sample"] == "100":
                assert entry["status"] == "capacity" and entry["settled"] == 768
                assert "messages" not in entry and "rejection_checks" not in entry
                continue
            assert entry["status"] == "verified" and entry["rejection_checks"] == 4
            if mode != "v6":
                assert entry["outgoing"] == math.ceil(entry["bits"] / 16)
            else:
                assert 0 <= entry["exclamations"] <= entry["outgoing"] <= 36
            if i:
                assert "messages" not in entry
                continue
            messages = entry["messages"]
            assert len(messages) == entry["outgoing"]
            assert sum(map(len, messages)) == entry["characters"]
            if mode == "v6":
                assert sum(m.endswith("\uff01") for m in messages) == entry["exclamations"]
            else:
                assert all(book[j % len(book)].pattern.fullmatch(m) for j, m in enumerate(messages))
    home = (ROOT / "index.html").read_text(encoding="utf-8")
    assert 'id="chat-join"' in home and 'id="boundaries"' in home
    assert 'id="compare"' in home and "台本あり" in home
    assert 'id="conversation"' in home
    first = rows[0]
    assert first["fixed"]["bits"] == first["v6"]["bits"] == 656
    assert first["fixed"]["characters"] - first["v6"]["characters"] == 634
    assert f"{first['browser']['characters']:,}字" in (ROOT / "comparison.html").read_text(
        encoding="utf-8"
    )
    pair = (ROOT / "pages/transcripts.js").read_bytes()
    revision = sha256(pair).hexdigest()[:12]
    for source in ("site.js", "comparison.js"):
        code = (ROOT / "pages" / source).read_text(encoding="utf-8")
        assert f"./transcripts.js?v={revision}" in code
        assert "showPair(" in code and "./pages/data/chat-comparison.json" in code
    assert b"innerHTML" not in pair
    assert b"study.trials[0]" in pair and b"record.messages" in pair
    assert b"column(fixed," in pair and b"column(v6," in pair
    page = (ROOT / "comparison.html").read_text(encoding="utf-8")
    script = (ROOT / "pages/comparison.js").read_bytes()
    assert f"comparison.js?v={sha256(script).hexdigest()[:12]}" in page
    assert b"innerHTML" not in script
