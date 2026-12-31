"""Start the chat lab on a private loopback port and open the local URL."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from cast_chat import builder
from probe_qwen3_chat import run_probe

from lsteg.local.assets import Assets
from lsteg.local.cast import cast_batch
from lsteg.local.fixed import fixed_trial
from lsteg.local.httpd import Lab, LocalServer, Progress
from lsteg.local.samples import SAMPLES
from lsteg.local.selection import Trial, choose_chat
from lsteg.steg.cast_script import ROLES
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
        secret = SAMPLES[sample]

        def trial(_: int, update: Progress) -> Trial:
            return run_probe(
                assets.server,
                assets.model,
                True,
                secret,
                update,
                version="v6" if version == "select" else version,
            )

        questions = INCOMING
        if version == "cast":
            metrics, messages, restored = cast_batch(builder(assets), secret, progress)
            questions = tuple(q for q, _ in ROLES)
        elif version == "select":
            metrics, messages, restored = choose_chat(secret, 3, trial, progress, cast=False)
        else:
            metrics, messages, restored = trial(1, progress)
        return {
            "control": fixed_trial(vocabulary, secret)
            if version in {"cast", "v6", "select"}
            else None,
            "metrics": metrics,
            "restored": restored,
            "turns": list(zip(questions[: len(messages)], messages, strict=True)),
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
