"""Start the chat lab on a private loopback port and open the local URL."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from cast_chat import builder
from probe_qwen3_chat import run_probe
from qwen3_cover import server

from lsteg.local.assets import Assets
from lsteg.local.cast import cast_batch
from lsteg.local.exchange import Receive, Send, export_key
from lsteg.local.fixed import fixed_trial
from lsteg.local.httpd import Lab, LocalServer, Progress
from lsteg.local.samples import SAMPLES
from lsteg.local.selection import Trial, choose_chat
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.payload import generate_master_key
from lsteg.steg.cast_chat import decode_cast
from lsteg.steg.cast_script import ROLES
from lsteg.steg.fixed_chat import decode_fixed, phrasebook
from lsteg.steg.qwen3_chat import INCOMING, decode_chat

ROOT = Path(__file__).resolve().parents[1]
VOCABULARY = ROOT / "pages/data/chat-v1.json"


def fixed(secret: str, export: bool) -> dict[str, object]:
    master = generate_master_key() if export else None
    result = fixed_trial(VOCABULARY, secret, master=master)
    if master is not None:
        result.update(version="fixed", key=export_key(master))
    return result


def generate(
    assets: Assets, secret: str, version: str, progress: Progress, *, export: bool
) -> dict[str, object]:
    if version == "fixed":
        return fixed(secret, export)
    master = generate_master_key() if export else None
    wire = "v6" if version == "select" else version

    def trial(_: int, update: Progress) -> Trial:
        return run_probe(
            assets.server, assets.model, True, secret, update, version=wire, master=master
        )

    questions = INCOMING
    if version == "cast":
        metrics, messages, restored = cast_batch(builder(assets), secret, progress, master=master)
        questions = tuple(q for q, _ in ROLES)
    elif version == "select":
        metrics, messages, restored = choose_chat(secret, 3, trial, progress, cast=False)
    else:
        metrics, messages, restored = trial(1, progress)
    result: dict[str, object] = {
        "control": fixed(secret, export) if version in {"cast", "v6", "select"} else None,
        "metrics": metrics,
        "restored": restored,
        "turns": list(zip(questions[: len(messages)], messages, strict=True)),
    }
    if master is not None:
        result.update(version=wire, key=export_key(master))
    return result


def receive(assets: Assets, request: Receive, progress: Progress) -> str:
    version, messages, key = request.version, request.messages, request.key
    if version == "fixed":
        return decode_fixed(phrasebook(VOCABULARY.read_bytes()), messages, key)
    progress("モデルの照合と起動")
    if version == "cast":
        n = min(len(messages) + int(request.recover), len(ROLES))
        tables = builder(assets)(n, progress)
        return decode_cast(tables, messages, key, recover=request.recover)
    with server(assets.server, assets.model) as conn:
        progress("返信の本文からメモを復号中")
        return decode_chat(Qwen3Source(conn), messages, key, version=version)


def make_lab(assets: Assets) -> Lab:
    def experiment(sample: str, version: str, progress: Progress) -> dict[str, object]:
        return generate(assets, SAMPLES[sample], version, progress, export=False)

    def exchange(request: Send | Receive, progress: Progress) -> dict[str, object]:
        if isinstance(request, Send):
            return generate(assets, request.text, request.version, progress, export=True)
        return {"restored": receive(assets, request, progress)}

    return Lab(assets, experiment, exchange)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    assets = Assets.discover(ROOT / "artifacts/chat")
    with LocalServer(make_lab(assets), ROOT / "local") as local:
        print(f"Qwen3 Chat Lab: {local.url}/  (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(local.url)
        try:
            local.serve_forever()
        except KeyboardInterrupt:
            print("Stopping. Waiting for any active experiment to finish.")


if __name__ == "__main__":
    main()
