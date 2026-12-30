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
from lsteg.steg.qwen3_chat import DENSE_PROFILE, WIDE_PROFILE

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="List cases without running inference")
    args = parser.parse_args()
    assets = Assets.discover(ROOT / "artifacts/chat")
    if not args.plan and assets.missing():
        parser.error("Use start-chat.cmd to prepare the model and runtime first.")
    for profile in (DENSE_PROFILE, WIDE_PROFILE):
        for sample in ("37", "48", "100", "tail"):
            text = SAMPLES[sample]
            record: dict[str, object] = {
                "profile": profile.revision,
                "sample": sample,
                "bits": transport_bits(text, profile),
            }
            if not args.plan:
                start = time.perf_counter()
                try:
                    metrics, _, _ = run_probe(
                        assets.server,
                        assets.model,
                        True,
                        text,
                        dense=profile == DENSE_PROFILE,
                        wide=profile == WIDE_PROFILE,
                    )
                except OllamaDirectCapacityError:
                    record["status"] = "capacity"
                    record["seconds"] = round(time.perf_counter() - start, 2)
                else:
                    record["status"] = "verified"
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
