"""Recalculate the published paired ratings or verify a fresh Qwen3 replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
MODES = ("neutral", "sampled", "embedded")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replies", type=Path)
    parser.add_argument("--scenes", type=Path)
    args = parser.parse_args()
    study = json.loads((ROOT / "pages/data/reply-study.json").read_bytes())
    for name, path in (("replies", args.replies), ("scenes", args.scenes)):
        if path:
            actual = [json.loads(line) for line in path.read_bytes().splitlines()]
            if actual != study[name]:
                parser.error(f"{path} differs from published {name}, cannot reuse scores")
    review = study["review"]
    rows = study["replies"]
    ratings = [
        dict(zip(order, scores, strict=True))
        for order, scores in zip(review["order"], review["scores"], strict=True)
    ]
    if len(rows) != len(ratings):
        raise ValueError("rating count mismatch")
    result = {}
    for mode in MODES:
        chars = sum(len(row[mode]["reply"]) for row in rows)
        result[mode] = {
            "n": len(rows),
            "naturalness": mean(r[mode][0] for r in ratings),
            "relevance": mean(r[mode][1] for r in ratings),
            "bits_per_char": sum(row[mode]["cost"] for row in rows) / chars,
        }
    scenes = study["scenes"]
    topics = {}
    for question in dict.fromkeys(scene["question"] for scene in scenes):
        group = [row for row in scenes if row["question"] == question]
        entropy = sum(row["entropy"] for row in group)
        topics[question] = {
            "n": len(group),
            "entropy_per_reply": entropy / len(group),
            "entropy_per_char": entropy / sum(len(row["reply"]) for row in group),
        }
    print(json.dumps({"conditions": result, "questions": topics}, indent=2))


if __name__ == "__main__":
    main()
