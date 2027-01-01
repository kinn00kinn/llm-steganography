"""Start the local chat interface."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from lsteg.local.assets import Assets
from lsteg.local.chat import make_lab
from lsteg.local.httpd import LocalServer

ROOT = Path(__file__).resolve().parents[1]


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
