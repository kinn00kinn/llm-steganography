"""Only manually reviewed, synthetic Qwen3 replies may appear on the public page."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from lsteg.steg.qwen3_chat import INCOMING

ROOT = Path(__file__).resolve().parents[2]
REVIEWED = (
    "717d3699a57b7808f9695ea0c3edc7a39cf0485915d19f30be5e04fe885ced19",
    "b38f41952ee3432910c5e494a8e8398cfae04dfd43b4137c2c0cab37885e8e5c",
    "a5f904e53566d5fc431171a1346a6259e84fb3abc145b6daf40e86239f40e267",
    "9f6a3da8e7c1a4d5117ce6f0de488d8be7ccf3a014445480339925a4a97c2229",
)


def test_brief_chat_records() -> None:
    planned = subprocess.run(
        [sys.executable, "scripts/benchmark_qwen3_chat.py", "--brief", "--plan"],
        capture_output=True,
        check=True,
        cwd=ROOT,
        timeout=30,
    )
    cases = [json.loads(line) for line in planned.stdout.splitlines()]
    records = json.loads((ROOT / "pages/data/brief-chat.json").read_bytes())
    section = (
        (ROOT / "records.html")
        .read_text(encoding="utf-8")
        .split('id="brief-chat"', 1)[1]
        .split("</section>", 1)[0]
    )
    assert "./pages/data/brief-chat.json" in section
    assert len(cases) == len(records) == 6
    cards = section.split("<details")[1:]
    assert len(cards) == len(REVIEWED)
    verified = 0
    total, exclamations = 0, 0
    for case, row in zip(cases, records, strict=True):
        assert case.items() <= row.items()
        cells = section.split(f'data-sample="{row["sample"]}"', 1)[1].split("</tr>", 1)[0]
        column = row["trial"] if row["profile"].endswith("v4") else 3
        cell = cells.split("<td")[column].split("</td>", 1)[0]
        if row["status"] == "capacity":
            assert set(row) == set(case) | {"status", "settled_bits", "seconds"}
            assert 0 <= row["settled_bits"] < row["bits"] and row["seconds"] > 0
            assert f"{row['settled_bits']} bit" in cell and "上限到達" in cell
            assert f"あと{row['bits'] - row['settled_bits']}ビット" in section
            continue
        assert row["status"] == "verified" and row["rejection_checks"] == 3
        assert set(row) == set(case) | {
            "status",
            "characters",
            "outgoing",
            "exclamations",
            "sender_seconds",
            "receiver_seconds",
            "rejection_checks",
        }
        card = cards[verified]
        sent = re.findall(r'<p class="outgoing">([^<]+)</p>', card)
        prompts = re.findall(r'<p class="incoming">([^<]+)</p>', card)
        assert tuple(prompts) == INCOMING[: len(sent)]
        assert sha256("\n".join(sent).encode()).hexdigest() == REVIEWED[verified]
        verified += 1
        assert sum(map(len, sent)) == row["characters"]
        assert len(sent) == row["outgoing"]
        assert sum(t.endswith("！") for t in sent) == row["exclamations"]  # noqa: RUF001
        assert f"{row['characters']}字" in cell and f"{len(sent)}通" in cell
        assert f"{row['bits'] / row['characters']:.2f} bit/字" in cell
        assert f"送信{len(sent)}通・{row['characters']}字" in card
        assert f"{row['exclamations']}通です" in card
        total += len(sent)
        exclamations += row["exclamations"]
    assert verified == len(REVIEWED)
    assert f"{total}通中{exclamations}通" in section
