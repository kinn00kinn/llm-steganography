"""Start the chat lab on a private loopback port and open the local URL."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from probe_qwen3_chat import run_probe

from lsteg.local.assets import Assets
from lsteg.local.fixed import fixed_trial
from lsteg.local.httpd import Lab, LocalServer, Progress
from lsteg.local.samples import SAMPLES
from lsteg.steg.qwen3_chat import INCOMING

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    assets = Assets.discover(ROOT / "artifacts/chat")

    def experiment(sample: str, version: str, progress: Progress) -> dict[str, object]:
        vocabulary = ROOT / "pages/data/chat-v1.json"
        if version == "fixed":
            return fixed_trial(vocabulary, SAMPLES[sample])
        metrics, messages, restored = run_probe(
            assets.server,
            assets.model,
            True,
            SAMPLES[sample],
            progress,
            version=version,
        )
        return {
            "control": fixed_trial(vocabulary, SAMPLES[sample]) if version == "v6" else None,
            "metrics": metrics,
            "restored": restored,
            "turns": list(zip(INCOMING[: len(messages)], messages, strict=True)),
        }

    with LocalServer(Lab(assets, experiment), ROOT / "local") as server:
        print(f"Qwen3 Chat Lab: {server.url}/  (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopping. Waiting for any active experiment to finish.")


if __name__ == "__main__":
    main()
