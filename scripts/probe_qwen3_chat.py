"""Run the synthetic Qwen3 chat pilot, restarting the model for the receiver."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from lsteg.local.samples import SAMPLES
from lsteg.local.transcript import lines, parse_lines, verify_rejections
from lsteg.model.qwen3_local import Qwen3Source
from lsteg.model.qwen3_runtime import server
from lsteg.payload import generate_master_key
from lsteg.steg.compact_cover import InvalidCoverError, transport_bits
from lsteg.steg.ollama_direct import OllamaDirectCapacityError, OllamaDirectDeterminismError
from lsteg.steg.qwen3_chat import (
    CHAT_PROFILES,
    INCOMING,
    PROFILE,
    chat_profile,
    decode_chat,
    encode_chat,
)


def receive(executable: Path, model: Path, negative: bool, version: str) -> None:
    key = sys.stdin.buffer.read(32)
    messages = parse_lines(sys.stdin.buffer.read().decode("utf-8"))
    with server(executable, model) as conn:
        source = Qwen3Source(conn)
        restored = decode_chat(source, messages, key, version=version)
        checks = 0
        if negative:
            checks = verify_rejections(
                lambda text, k: decode_chat(Qwen3Source(conn), text, k, version=version),
                messages,
                key,
                edit=version == "v6",
            )
        # Only the parent receives the authenticated result.
        print(json.dumps([restored, source.calls, checks]))


def run_probe(
    executable: Path,
    model: Path,
    negative: bool,
    sample: str,
    progress: Callable[[str], None] | None = None,
    *,
    version: str = "v1",
    master: bytes | None = None,
    on_bits: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, object], tuple[str, ...], str]:
    """Share the same experiment with the local UI, exposing no unverified text."""

    def report_bits(settled: int, total: int) -> None:
        if on_bits:
            on_bits(settled, total)
        if progress:
            progress(f"返信を生成中　{settled} / {total} ビット確定")

    profile = chat_profile(version=version)
    key = generate_master_key() if master is None else master
    start = time.perf_counter()
    if progress:
        progress("モデルの照合と起動")
    with server(executable, model) as conn:
        if progress:
            progress("Qwen3 で返信を生成中")
        source = Qwen3Source(conn)
        messages = encode_chat(source, sample, key, version=version, on_bits=report_bits)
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
        "--version",
        version,
    ]
    if negative:
        command.append("--negative")
    receiver = subprocess.run(
        command,
        input=key + lines(messages).encode("utf-8"),
        stdout=subprocess.PIPE,
        check=True,
    )
    restored, calls, checks = json.loads(receiver.stdout)
    if restored != sample:
        raise InvalidCoverError
    elapsed = time.perf_counter() - generated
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
            "rejection_checks": checks,
        },
        messages,
        restored,
    )


def probe(executable: Path, model: Path, negative: bool, sample: str, version: str) -> None:
    metrics, messages, _ = run_probe(executable, model, negative, sample, version=version)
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
    mode.add_argument("--version", choices=tuple(CHAT_PROFILES), default="v1")
    mode.add_argument("--wide", dest="version", action="store_const", const="v3")
    mode.add_argument("--dense", dest="version", action="store_const", const="v2")
    parser.add_argument("--receive", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.receive:
            receive(args.server, args.model, args.negative, args.version)
        else:
            probe(args.server, args.model, args.negative, SAMPLES[args.sample], args.version)
    except (
        InvalidCoverError,
        OllamaDirectCapacityError,
        OllamaDirectDeterminismError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"Chat verification failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
