"""Keep the published comparison in sync with the model-free experiment plan."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_long_chat_evidence() -> None:
    planned = subprocess.run(
        [sys.executable, "scripts/benchmark_qwen3_chat.py", "--plan"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        timeout=30,
    )
    cases = [json.loads(line) for line in planned.stdout.splitlines()]
    published = json.loads((ROOT / "pages/data/long-chat.json").read_bytes())
    assert len(cases) == len(published) == 8
    site = (ROOT / "records.html").read_text(encoding="utf-8")
    section = site.split('id="long-chat"', 1)[1].split("</section>", 1)[0]
    assert "./pages/data/long-chat.json" in section
    for case, row in zip(cases, published, strict=True):
        assert case.items() <= row.items()
        common = {"profile", "sample", "bits", "status"}
        html = section.split(f'data-sample="{row["sample"]}"', 1)[1].split("</tr>", 1)[0]
        assert f"<td>{row['bits']}</td>" in html
        version = row["profile"][-2:]
        cell = html.split(f'data-version="{version}"', 1)[1].split("</td>", 1)[0]
        if row["status"] == "capacity":
            assert set(row) == common | {"seconds"}
            assert type(row["seconds"]) is float and row["seconds"] > 0
            assert "上限到達" in cell
        else:
            assert row["status"] == "verified"
            assert set(row) == common | {
                "characters",
                "outgoing",
                "sender_seconds",
                "receiver_seconds",
                "rejection_checks",
            }
            assert row["rejection_checks"] == 3
            assert 2 <= row["outgoing"] <= 36
            assert row["sender_seconds"] > 0 and row["receiver_seconds"] > 0
            assert f"{row['characters']}字" in cell
            assert f"{row['outgoing']}通" in cell
            assert f"{row['bits'] / row['characters']:.2f}" in cell
