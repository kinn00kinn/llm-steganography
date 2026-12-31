"""Verify the published search metrics from synthetic messages and no chat text."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path

from lsteg.local.samples import SAMPLES
from lsteg.steg.cast_chat import REVISION, rows_for
from lsteg.steg.compact_cover import transport_bits
from lsteg.steg.qwen3_chat import ADAPTIVE_PROFILE

ROOT = Path(__file__).resolve().parents[2]
PIN = "ad1e3c3bf2031229d3acc5682409f696c4fe4217065fa9b2631a948da27bb113"


def test_selected_chat_metrics() -> None:
    raw = (ROOT / "pages/data/chat-selection.json").read_bytes()
    assert sha256(raw).hexdigest() == PIN
    data = json.loads(raw)
    assert set(data) == {"cast", "kamakura"}
    assert [r["sample"] for r in data["cast"]] == ["100", "48", "6", "9", "19", "37", "tail", "100"]
    page = (ROOT / "comparison.html").read_text(encoding="utf-8")
    assert 'id="selection"' in page and 'id="batch"' in page and 'id="batch-results"' in page
    assert 'href="./comparison.html#selection"' in (ROOT / "index.html").read_text(encoding="utf-8")
    total = 0
    for row in [*data["cast"], data["kamakura"]]:
        secret = SAMPLES[row["sample"]]
        assert row["bits"] == transport_bits(secret, ADAPTIVE_PROFILE)
        attempts = row["attempts"]
        ranked = [
            (
                max(0, r["characters"] - 500),
                r["defects"],
                r["characters"] + 2 * r["outgoing"],
                r["characters"],
                i,
            )
            for i, r in enumerate(attempts, 1)
            if r["status"] == "verified"
        ]
        assert row["selected"] == min(ranked)[-1]
        if row["profile"] == REVISION:
            assert row["outgoing"] == row["recovered"] == rows_for(secret)
            assert row["exact"] and row["rejection_checks"] == 4
            assert len(attempts) == len(ranked) == 8
            assert row["characters"] == min(ranked)[-2]
            assert math.isclose(
                row["sender_seconds"] + row["receiver_seconds"],
                row["search_seconds"],
                abs_tol=0.011,
            )
            for r in attempts:
                assert set(r) == {"status", "characters", "outgoing", "defects"}
                assert r["outgoing"] == row["outgoing"] and r["defects"] >= 0
                total += r["outgoing"]
        else:
            assert len(attempts) == 3 and len(ranked) == 2
            assert attempts[1]["status"] == "capacity" and attempts[1]["settled"] < row["bits"]
            assert all(r["rejection_checks"] == 4 for r in (attempts[0], attempts[2]))
    assert total == 760
    assert "452字 → 441字" in page
    assert data["cast"][0]["attempts"][0]["characters"] == 452
    assert data["cast"][0]["characters"] == 441
    assert data["cast"][-1]["characters"] == 445
