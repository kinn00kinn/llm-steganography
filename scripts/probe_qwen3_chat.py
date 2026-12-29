"""Run the synthetic Qwen3 chat pilot, restarting the model for the receiver."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from qwen3_cover import server

from lsteg.model.qwen3_local import Qwen3Source
from lsteg.payload import generate_master_key
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError
from lsteg.steg.qwen3_chat import INCOMING, PROFILE, decode_chat, encode_chat

SAMPLES = {6: "ゴイゴイスー", 9: "スーを差し上げます"}


def receive(executable: Path, model: Path, negative: bool) -> None:
    key = sys.stdin.buffer.read(32)
    messages = tuple(json.loads(sys.stdin.buffer.read()))
    with server(executable, model) as conn:
        source = Qwen3Source(conn)
        restored = decode_chat(source, messages, key)
        if negative:
            if len(messages) < 2 or messages[0] == messages[1]:
                raise RuntimeError("cannot test swapping two distinct messages")
            cases = [
                (generate_master_key(), messages),
                (key, messages[:-1]),
                (key, (messages[1], messages[0], *messages[2:])),
            ]
            for test_key, text in cases:
                try:
                    decode_chat(Qwen3Source(conn), text, test_key)
                except InvalidCoverError:
                    continue
                raise RuntimeError("unexpected acceptance")
        # Only the parent receives the authenticated result.
        print(json.dumps([restored, source.calls]))


def probe(executable: Path, model: Path, negative: bool, sample: str) -> None:
    key = generate_master_key()
    start = time.perf_counter()
    with server(executable, model) as conn:
        source = Qwen3Source(conn)
        messages = encode_chat(source, sample, key)
    generated = time.perf_counter()
    command = [
        sys.executable,
        __file__,
        "--server",
        str(executable),
        "--model",
        str(model),
        "--receive",
    ]
    if negative:
        command.append("--negative")
    receiver = subprocess.run(
        command,
        input=key + json.dumps(messages).encode(),
        stdout=subprocess.PIPE,
        check=True,
    )
    restored, calls = json.loads(receiver.stdout)
    if restored != sample:
        raise InvalidCoverError
    elapsed = time.perf_counter() - generated
    print(
        json.dumps(
            {
                "profile": PROFILE.revision,
                "sample_characters": len(sample),
                "exact": True,
                "outgoing": len(messages),
                "characters": sum(map(len, messages)),
                "encode_requests": source.calls,
                "decode_requests": calls,
                "sender_seconds": round(generated - start, 2),
                "receiver_seconds": round(elapsed, 2),
                "rejection_checks": 3 if negative else 0,
            }
        )
    )
    for i, message in enumerate(messages):
        print(f"相手　{INCOMING[i]}\n自分　{message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=int, choices=tuple(SAMPLES), default=6)
    parser.add_argument("--negative", action="store_true", help="Check wrong key, loss and swap")
    parser.add_argument("--receive", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.receive:
            receive(args.server, args.model, args.negative)
        else:
            probe(args.server, args.model, args.negative, SAMPLES[args.sample])
    except (
        InvalidCoverError,
        OllamaDirectCapacityError,
        OllamaDirectDeterminismError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"Chat verification failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
