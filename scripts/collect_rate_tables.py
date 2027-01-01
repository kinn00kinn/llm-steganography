"""Replay reviewed replies and record numeric candidate tables for offline analysis."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path

from benchmark_replies import CONFIG, scene_prompt

from lsteg.local.assets import Assets
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.model.qwen3_runtime import server
from lsteg.steg.frequencies import frequency_table_entropy
from lsteg.steg.ollama_direct import (
    OllamaCandidateSource,
    build_ollama_frequency_table,
    settled_next_token_candidates,
)
from lsteg.steg.qwen3_chat import BRIEF_PROFILE, INCOMING, _ChatSource

ROOT = Path(__file__).resolve().parents[1]


def positions(source: OllamaCandidateSource, prefix: str, reply: str) -> Iterator[dict]:
    line = ""
    while line != reply:
        response = settled_next_token_candidates(source, prefix + line, config=CONFIG)
        candidates, table = build_ollama_frequency_table(response.candidates, config=CONFIG)
        # As in benchmark_replies, undo the length term on the surviving v4 support.
        lengths = [len(token.decode()) for token in candidates]
        scores = [
            max(c.logprob for c in response.candidates if c.raw_bytes == token) + 0.8 * (length - 1)
            for token, length in zip(candidates, lengths, strict=True)
        ]
        suffix = reply[len(line) :].encode()
        (chosen,) = (token for token in candidates if suffix.startswith(token))
        line += chosen.decode()
        yield {
            "lengths": lengths,
            "scores": [round(x - max(scores), 8) for x in scores],
            "frequencies": table.frequencies,
            "entropy": frequency_table_entropy(table),
        }


def collect(backend: Qwen3Source) -> Iterator[dict]:
    study = json.loads((ROOT / "pages/data/reply-study.json").read_bytes())
    source = _ChatSource(backend, BRIEF_PROFILE)
    for i, row in enumerate(study["replies"]):
        thread, turn = divmod(i, 8)
        if (row["thread"], row["turn"], row["question"]) != (thread + 1, turn + 1, INCOMING[turn]):
            raise ValueError("unexpected study order")
        prefix = "".join(x["embedded"]["reply"] for x in study["replies"][i - turn : i])
        for mode in ("embedded", "neutral", "sampled"):
            data = row[mode]
            tables = list(positions(source, prefix, data["reply"]))
            yield checked(mode, i, data, tables)


def collect_scenes(backend: Qwen3Source) -> Iterator[dict]:
    study = json.loads((ROOT / "pages/data/reply-study.json").read_bytes())
    for i, data in enumerate(study["scenes"]):
        scene = _ChatSource(backend, BRIEF_PROFILE, partial(scene_prompt, data["question"]))
        yield checked("scenes", i, data, list(positions(scene, "", data["reply"])))


def checked(mode: str, index: int, row: dict, tables: list[dict]) -> dict:
    entropy = round(sum(t.pop("entropy") for t in tables), 6)
    if len(tables) != row["steps"] or entropy != row["entropy"]:
        raise ValueError(f"replay mismatch at {mode} {index}: {entropy} vs {row['entropy']}")
    return {"mode": mode, "index": index, "tables": tables}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", action="store_true")
    args = parser.parse_args()
    assets = Assets.discover(ROOT / "artifacts/chat")
    if assets.missing():
        parser.error("Prepare pinned assets with start-chat.cmd first.")
    with server(assets.server, assets.model) as conn, args.out.open("x", encoding="utf-8") as out:
        replay = collect_scenes if args.scenes else collect
        for row in replay(Qwen3Source(conn)):
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            if row["mode"] != "neutral":
                print(row["mode"], row["index"], flush=True)


if __name__ == "__main__":
    main()
