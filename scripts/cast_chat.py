"""Run the local Qwen3 cast chat experiment or read/write authenticated files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lsteg.local.assets import Assets
from lsteg.local.cast import Build, cast_batch
from lsteg.local.samples import SAMPLES
from lsteg.local.selection import Progress
from lsteg.local.transcript import lines, parse_lines
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.model.qwen3_runtime import server
from lsteg.payload import PayloadCodecError, read_master_key
from lsteg.steg.cast_chat import Role, cast_tables, decode_cast
from lsteg.steg.cast_script import ROLES
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError

ROOT = Path(__file__).resolve().parents[1]


def builder(assets: Assets) -> Build:
    def build(count: int, progress: Progress) -> tuple[Role, ...]:
        with server(assets.server, assets.model) as conn:
            return cast_tables(
                Qwen3Source(conn), count, lambda n: progress(f"名前の候補を照合中　{n} / {count}")
            )

    return build


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    bench = sub.add_parser("bench")
    bench.add_argument("--samples", nargs="+", choices=list(SAMPLES), default=["100", "48", "6"])
    encode = sub.add_parser("encode")
    decode = sub.add_parser("decode")
    for command in (encode, decode):
        command.add_argument("--key-file", type=Path, required=True)
        command.add_argument("--input", type=Path, required=True)
    for command in (encode, decode, bench):
        command.add_argument("--out", type=Path, required=True)
    for command in (encode, bench):
        command.add_argument("--attempts", type=int, choices=range(1, 17), default=8)
    decode.add_argument("--recover-one", action="store_true")
    args = parser.parse_args()
    assets = Assets.discover(ROOT / "artifacts/chat")
    if assets.missing():
        parser.error("Use start-chat.cmd to prepare Qwen3 first.")
    build = builder(assets)
    if args.out.exists():
        parser.error("Choose a new output file.")

    def log(stage: str) -> None:
        print(stage, flush=True)

    try:
        if args.mode == "bench":
            with args.out.open("x", encoding="utf-8") as stream:
                for name in args.samples:
                    metrics, _, _ = cast_batch(build, SAMPLES[name], log, attempts=args.attempts)
                    print(json.dumps(dict(metrics, sample=name)), file=stream, flush=True)
            return
        key = read_master_key(args.key_file)
        with args.input.open("rb") as f:
            data = f.read(8193)
        if len(data) > 8192:
            raise InvalidCoverError
        text = data.decode("utf-8-sig")
        if args.mode == "encode":
            _, replies, _ = cast_batch(build, text, log, attempts=args.attempts, master=key)
            output = lines(replies)
        else:
            replies = parse_lines(text)
            count = min(len(replies) + int(args.recover_one), len(ROLES))
            output = decode_cast(build(count, log), replies, key, recover=args.recover_one)
        with args.out.open("xb") as dest:
            dest.write(output.encode())
    except (
        InvalidCoverError,
        PayloadCodecError,
        OllamaDirectCapacityError,
        OllamaDirectDeterminismError,
        UnicodeError,
    ) as error:
        parser.exit(1, f"Cast chat failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
