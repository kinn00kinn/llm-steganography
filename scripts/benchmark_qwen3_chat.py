"""Repeat the long-sample comparison with the local lab assets, emitting JSON lines."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from probe_qwen3_chat import run_probe

from lsteg.local.assets import Assets
from lsteg.local.samples import SAMPLES
from lsteg.steg.compact_cover import transport_bits
from lsteg.steg.ollama_direct import OllamaDirectCapacityError
from lsteg.steg.qwen3_chat import CHAT_PROFILES

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="List cases without running inference")
    parser.add_argument(
        "--brief", action="store_true", help="Test 37 and 48 characters twice on v4 and once on v5"
    )
    args = parser.parse_args()
    assets = Assets.discover(ROOT / "artifacts/chat")
    if not args.plan and assets.missing():
        parser.error("Use start-chat.cmd to prepare the model and runtime first.")
    versions = ("v4", "v4", "v5") if args.brief else ("v2", "v3")
    samples = ("37", "48") if args.brief else ("37", "48", "100", "tail")
    settled = 0

    def record_progress(done: int, total: int) -> None:
        nonlocal settled
        settled = done

    for trial, version in enumerate(versions, start=1):
        profile = CHAT_PROFILES[version]
        for sample in samples:
            text = SAMPLES[sample]
            record: dict[str, object] = {
                "profile": profile.revision,
                "sample": sample,
                "bits": transport_bits(text, profile),
            }
            if args.brief:
                record["trial"] = versions[:trial].count(version)
            if not args.plan:
                settled = 0
                start = time.perf_counter()
                try:
                    metrics, messages, _ = run_probe(
                        assets.server,
                        assets.model,
                        True,
                        text,
                        version=version,
                        on_bits=record_progress,
                    )
                except OllamaDirectCapacityError:
                    record["status"] = "capacity"
                    record["seconds"] = round(time.perf_counter() - start, 2)
                    if args.brief:
                        record["settled_bits"] = settled
                else:
                    record["status"] = "verified"
                    if args.brief:
                        record["exclamations"] = sum(line.endswith("！") for line in messages)  # noqa: RUF001
                    for key in (
                        "characters",
                        "outgoing",
                        "sender_seconds",
                        "receiver_seconds",
                        "rejection_checks",
                    ):
                        record[key] = metrics[key]
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
