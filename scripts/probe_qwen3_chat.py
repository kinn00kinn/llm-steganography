"""Run the synthetic Qwen3 chat pilot, restarting the model for the receiver."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from qwen3_cover import server

from lsteg.local.samples import SAMPLES
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.payload import generate_master_key
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError
from lsteg.steg.qwen3_chat import INCOMING, PROFILE, chat_profile, decode_chat, encode_chat


def receive(executable: Path, model: Path, negative: bool, dense: bool, wide: bool) -> None:
    key = sys.stdin.buffer.read(32)
    messages = tuple(json.loads(sys.stdin.buffer.read()))
    with server(executable, model) as conn:
        source = Qwen3Source(conn)
        restored = decode_chat(source, messages, key, dense=dense, wide=wide)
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
                    decode_chat(Qwen3Source(conn), text, test_key, dense=dense, wide=wide)
                except InvalidCoverError:
                    continue
                raise RuntimeError("unexpected acceptance")
        # Only the parent receives the authenticated result.
        print(json.dumps([restored, source.calls]))


def run_probe(
    executable: Path,
    model: Path,
    negative: bool,
    sample: str,
    progress: Callable[[str], None] | None = None,
    *,
    dense: bool = False,
    wide: bool = False,
) -> tuple[dict[str, object], tuple[str, ...], str]:
    """Share the same experiment with the local UI, exposing no unverified text."""

    def report_bits(settled: int, total: int) -> None:
        if progress:
            progress(f"返信を生成中　{settled} / {total} ビット確定")

    key = generate_master_key()
    start = time.perf_counter()
    if progress:
        progress("モデルの照合と起動")
    with server(executable, model) as conn:
        if progress:
            progress("Qwen3 で返信を生成中")
        source = Qwen3Source(conn)
        messages = encode_chat(source, sample, key, dense=dense, wide=wide, on_bits=report_bits)
    generated = time.perf_counter()
    if progress:
        progress("モデルを再起動して復号と検証を実行中")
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
    if wide:
        command.append("--wide")
    elif dense:
        command.append("--dense")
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
    profile = chat_profile(dense=dense, wide=wide)
    return (
        {
            "profile": profile.revision,
            "bits": transport_bits(sample, profile),
            "baseline_bits": transport_bits(sample, PROFILE),
            "sample_characters": len(sample),
            "exact": True,
            "outgoing": len(messages),
            "characters": sum(map(len, messages)),
            "encode_requests": source.calls,
            "decode_requests": calls,
            "sender_seconds": round(generated - start, 2),
            "receiver_seconds": round(elapsed, 2),
            "rejection_checks": 3 if negative else 0,
        },
        messages,
        restored,
    )


def probe(
    executable: Path, model: Path, negative: bool, sample: str, dense: bool, wide: bool
) -> None:
    metrics, messages, _ = run_probe(executable, model, negative, sample, dense=dense, wide=wide)
    print(json.dumps(metrics))
    for i, message in enumerate(messages):
        print(f"相手　{INCOMING[i]}\n自分　{message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", choices=tuple(SAMPLES), default="6")
    parser.add_argument("--negative", action="store_true", help="Check wrong key, loss and swap")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wide", action="store_true", help="Use the experimental v3 chat profile")
    mode.add_argument(
        "--dense", action="store_true", help="Use the compact Japanese chat v2 profile"
    )
    parser.add_argument("--receive", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.receive:
            receive(args.server, args.model, args.negative, args.dense, args.wide)
        else:
            probe(
                args.server, args.model, args.negative, SAMPLES[args.sample], args.dense, args.wide
            )
    except (
        InvalidCoverError,
        OllamaDirectCapacityError,
        OllamaDirectDeterminismError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"Chat verification failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
