"""Pin only the reviewed synthetic replies, their provenance and blinded ratings."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from lsteg.steg.qwen3_chat import INCOMING

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "pages/data/reply-study.json"
REVIEWED = "5ae6f47cbfb730fea15129fe2101c5ffbabe81d7ff706d589f417e0c7d8ce95c"
MODES = {"neutral", "sampled", "embedded"}


def test_replies_match_reviewed_conversations() -> None:
    assert sha256(STUDY.read_bytes()).hexdigest() == REVIEWED
    study = json.loads(STUDY.read_bytes())
    html = (ROOT / "records.html").read_text(encoding="utf-8")
    section = html.split('id="brief-chat"', 1)[1].split("</section>", 1)[0]
    threads = [
        re.findall(r'<p class="outgoing">([^<]+)</p>', card)
        for card in section.split("<details")[1:]
    ]
    assert len(threads) == 4
    assert section.split("<details")[3].startswith(' class="tile chat-ideas" id="kamakura"')
    assert len(threads[2]) == 27 and "小町通りかな！" in threads[2]  # noqa: RUF001
    assert len(study["replies"]) == 32
    for i, (row, order, scores) in enumerate(
        zip(study["replies"], study["review"]["order"], study["review"]["scores"], strict=True)
    ):
        thread, turn = divmod(i, 8)
        assert (row["thread"], row["turn"]) == (thread + 1, turn + 1)
        assert row["question"] == INCOMING[turn]
        assert row["embedded"]["reply"] == threads[thread][turn]
        assert len(order) == len(scores) == 3 and set(order) == MODES
        for mode, pair in zip(order, scores, strict=True):
            assert len(pair) == 2 and all(1 <= x <= 5 for x in pair)
            assert row[mode]["steps"] > 0 and row[mode]["cost"] >= 0
    assert len(study["scenes"]) == 24
    assert [row["seed"] for row in study["scenes"]] == [30217, 30218, 30219] * 8


def test_published_ratings_and_entropy(tmp_path: Path) -> None:
    cmd = [sys.executable, "scripts/summarize_replies.py"]
    data = json.loads(subprocess.check_output(cmd, cwd=ROOT, timeout=20))
    expected = {
        "neutral": (4.09, 4.41, 0.71),
        "sampled": (3.38, 3.72, 1.87),
        "embedded": (3.66, 3.94, 1.80),
    }
    html = (ROOT / "records.html").read_text(encoding="utf-8")
    for mode, values in expected.items():
        row = data["conditions"][mode]
        assert row["n"] == 32
        for key, expected_value in zip(
            ("naturalness", "relevance", "bits_per_char"), values, strict=True
        ):
            assert round(row[key], 2) == expected_value
            assert f"{expected_value:.2f}" in html
    assert len(data["questions"]) == 8
    for row in data["questions"].values():
        assert row["n"] == 3
        assert f"{row['entropy_per_reply']:.2f}" in html
    missing = tmp_path / "empty.jsonl"
    missing.touch()
    failed = subprocess.run([*cmd, "--replies", str(missing)], cwd=ROOT, capture_output=True)
    assert failed.returncode and b"cannot reuse scores" in failed.stderr


def test_review_uses_local_evidence_and_versioned_assets() -> None:
    for name in ("index.html", "records.html", "review.html", "model.html", "comparison.html"):
        page = (ROOT / name).read_text(encoding="utf-8")
        assets = re.findall(r"\./(pages/[\w.-]+)\?v=([a-f0-9]+)", page)
        assert assets
        for path, digest in assets:
            assert sha256((ROOT / path).read_bytes()).hexdigest()[:12] == digest
    script = (ROOT / "pages/review.js").read_text(encoding="utf-8")
    assert script.count("fetch(") == 1 and 'fetch("./pages/data/reply-study.json")' in script
    assert "innerHTML" not in script
    assert "createObjectURL" in script
