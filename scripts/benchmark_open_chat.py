"""Compare nested search budgets. Print aggregate measurements, never texts or keys."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import cast

from lsteg.local.assets import Assets
from lsteg.local.open_search import LIMITS, Search, search
from lsteg.local.open_sender import name_pool
from lsteg.local.samples import SAMPLES
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.model.qwen3_runtime import server
from lsteg.payload import generate_master_key
from lsteg.steg.phrase_chat import REVISION, decode_phrases

ROOT = Path(__file__).resolve().parents[1]


def quiet(_: str) -> None:
    pass


def measure(*, model: bool, limit: int) -> dict[str, object]:
    start = time.perf_counter()
    if model:
        assets = Assets.discover(ROOT / "artifacts/chat")
        assets.prepare(quiet)
        with server(assets.server, assets.model) as conn:
            pool = name_pool(Qwen3Source(conn), "地方のラジオ局で働く新人と先輩の物語", quiet)
    else:
        pool = name_pool(None, "", quiet)
    result: dict[str, object] = {"setup_seconds": round(time.perf_counter() - start, 2)}
    for label in ("100", "6", "48"):
        metrics, rows, _ = search(
            SAMPLES[label],
            generate_master_key(),
            REVISION,
            pool.propose,
            lambda m, k, r: decode_phrases(m, k, recover=r),
            quiet,
            Search(limit, False),
        )
        records = cast(list[dict[str, object]], metrics["attempts"])
        budgets: list[dict[str, object]] = []
        for n in LIMITS:
            if n > limit:
                break
            last = records[n - 1]
            if "best" not in last:
                budgets.append(dict(n=n, selected=None))
                continue
            picked = cast(int, last["best"])
            row = records[picked - 1]
            budgets.append(
                dict(
                    n=n,
                    selected=picked,
                    characters=row["characters"],
                    defects=row["defects"],
                    score=row["score"],
                    seconds=last["elapsed"],
                )
            )
        result[label] = dict(
            rows=len(rows),
            bits=metrics["bits"],
            seconds=metrics["search_seconds"],
            verified=sum(a["status"] == "verified" for a in records),
            budgets=budgets,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="Also measure Qwen3 ranking.")
    parser.add_argument("--limit", type=int, choices=LIMITS, default=256)
    args = parser.parse_args()
    for model in (False, True) if args.model else (False,):
        print(
            json.dumps({"qwen3" if model else "plain": measure(model=model, limit=args.limit)}),
            flush=True,
        )


if __name__ == "__main__":
    main()
