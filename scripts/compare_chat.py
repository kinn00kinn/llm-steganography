"""Collect verified synthetic chat trials. Raw output stays local pending review."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from probe_qwen3_chat import run_probe

from lsteg.local.assets import Assets
from lsteg.local.fixed import fixed_trial
from lsteg.local.samples import SAMPLES
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError
from lsteg.steg.qwen3_chat import ADAPTIVE_PROFILE

ROOT = Path(__file__).resolve().parents[1]
PLAN = ("48", "37", "19", "6", "9", "48", "37", "100", "tail")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixed", action="store_true", help="Use local phrases without Qwen3")
    parser.add_argument("--samples", nargs="+", choices=list(SAMPLES), default=PLAN)
    args = parser.parse_args()
    assets = Assets.discover(ROOT / "artifacts/chat")
    if not args.fixed and assets.missing():
        parser.error("Run start-chat.cmd to prepare Qwen3 first.")
    with args.out.open("x", encoding="utf-8") as out:
        for name in args.samples:
            secret = SAMPLES[name]
            settled = 0

            def progress(done: int, total: int) -> None:
                nonlocal settled
                settled = done

            start = time.perf_counter()
            row: dict[str, object] = {
                "sample": name,
                "bits": transport_bits(secret, ADAPTIVE_PROFILE),
            }
            try:
                if args.fixed:
                    result = fixed_trial(ROOT / "pages/data/chat-v1.json", secret)
                    metrics = result["metrics"]
                    messages = tuple(m for _, m in result["turns"])
                    settled = metrics["bits"]
                else:
                    metrics, messages, _ = run_probe(
                        assets.server, assets.model, True, secret, version="v6", on_bits=progress
                    )
            except OllamaDirectCapacityError:
                row["status"] = "capacity"
            except (InvalidCoverError, OllamaDirectDeterminismError, subprocess.CalledProcessError):
                row["status"] = "unverified"
            else:
                row.update(metrics, status="verified", messages=messages)
            row.update(settled=settled, seconds=round(time.perf_counter() - start, 4))
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(name, row["status"], settled, row.get("characters"), row["seconds"], flush=True)


if __name__ == "__main__":
    main()
