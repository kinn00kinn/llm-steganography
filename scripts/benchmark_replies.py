"""Measure matched Japanese replies under three conditions with pinned local Qwen3."""

# ruff: noqa: RUF001
from __future__ import annotations

import argparse
import json
import math
import random
import re
from functools import partial
from pathlib import Path

from lsteg.local.assets import Assets
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.model.qwen3_runtime import server
from lsteg.steg.frequencies import frequency_table_entropy
from lsteg.steg.ollama_direct import (
    OllamaCandidateSource,
    build_ollama_frequency_table,
    render_qwen25_raw_prompt,
    settled_next_token_candidates,
)
from lsteg.steg.qwen3_chat import BRIEF_PROFILE, INCOMING, _ChatSource

ROOT = Path(__file__).resolve().parents[1]
SEED = 30217
CONFIG = BRIEF_PROFILE.config
SCENES = (
    ("お祝い", "誕生日のプレゼント、マグカップでいい？", "誕生日のプレゼント、何が喜ばれるかな？"),
    ("持ち寄り", "持ち寄り会にはサラダを持っていく？", "持ち寄り会に何を作っていきたい？"),
    ("写真", "散歩中に夕焼けの写真を撮りたい？", "散歩中にどんな写真を撮りたい？"),
    ("雨の日", "雨なら駅前の映画館に行く？", "雨ならどんな過ごし方がいい？"),
)
SYSTEM = (
    "あなたは日本の大学生。親しい友達からの質問に、"
    "希望や理由を入れて15〜20字の一文で直接答えて。自然なタメ口で、文末に句点を付ける。"
)


def scene_prompt(question: str, partial: str) -> str:
    return (
        render_qwen25_raw_prompt(SYSTEM, question + " /no_think")
        + "<think>\n\n</think>\n\n"
        + partial
    )


def observe(
    source: OllamaCandidateSource, prefix: str, mode: str, seed: int, replay: str = ""
) -> dict[str, object]:
    """No payload encoder. Replay reviewed replies or sample on their fixed histories."""
    rng = random.Random(seed)
    line = ""
    costs = []
    entropy = []
    while not line.endswith(("。", "！", "？")):
        if len(line) >= 64:
            raise ValueError("reply exceeded 64 characters")
        response = settled_next_token_candidates(source, prefix + line, config=CONFIG)
        candidates, table = build_ollama_frequency_table(response.candidates, config=CONFIG)
        # Keep exactly the same visible support, undo v4's length adjustment for scoring.
        logits = [
            max(c.logprob for c in response.candidates if c.raw_bytes == token)
            + 0.8 * (len(token.decode()) - 1)
            for token in candidates
        ]
        weights = [math.exp(score - max(logits)) for score in logits]
        if mode == "embedded":
            suffix = replay[len(line) :].encode()
            (index,) = (i for i, token in enumerate(candidates) if suffix.startswith(token))
        elif mode == "neutral":
            index = rng.choices(range(len(candidates)), weights=weights)[0]
        elif mode == "sampled":
            index = table.symbol_for(rng.randrange(table.total))
        else:
            raise ValueError(mode)
        costs.append((max(logits) - logits[index] + math.log(sum(weights))) / math.log(2))
        entropy.append(frequency_table_entropy(table))
        line += candidates[index].decode()
    if mode == "embedded" and line != replay:
        raise ValueError("replay mismatch")
    return {
        "reply": line,
        "steps": len(costs),
        "cost": round(sum(costs), 6),
        "entropy": round(sum(entropy), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", action="store_true")
    args = parser.parse_args()
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    section = html.split('id="brief-chat"', 1)[1].split("</section>", 1)[0]
    threads = [
        re.findall(r'<p class="outgoing">([^<]+)</p>', card)
        for card in section.split("<details")[1:]
    ]
    if len(threads) != 4 or min(map(len, threads)) < 8:
        raise ValueError("missing reviewed trials")
    assets = Assets.discover(ROOT / "artifacts/chat")
    if assets.missing():
        parser.error("Prepare assets with start-chat.cmd first.")
    with (
        server(assets.server, assets.model) as conn,
        args.out.open("x", encoding="utf-8") as output,
    ):
        backend = Qwen3Source(conn)
        if args.scenes:
            for topic, closed, open_question in SCENES:
                for question in (closed, open_question):
                    scene = _ChatSource(backend, BRIEF_PROFILE, partial(scene_prompt, question))
                    for seed in range(SEED, SEED + 3):
                        observation = observe(scene, "", "sampled", seed)
                        print(
                            json.dumps(
                                dict(topic=topic, question=question, seed=seed, **observation),
                                ensure_ascii=False,
                            ),
                            file=output,
                            flush=True,
                        )
            return
        source = _ChatSource(backend, BRIEF_PROFILE)
        for i, replies in enumerate(threads):
            for turn in range(8):
                row: dict[str, object] = {
                    "thread": i + 1,
                    "turn": turn + 1,
                    "question": INCOMING[turn],
                }
                for mode in ("embedded", "neutral", "sampled"):
                    row[mode] = observe(
                        source,
                        "".join(replies[:turn]),
                        mode,
                        SEED + 8 * i + turn,
                        replies[turn] if mode == "embedded" else "",
                    )
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(i + 1, turn + 1, flush=True)


if __name__ == "__main__":
    main()
