"""Generate verified local candidates or restore one file with pinned Qwen3 8B."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from lsteg.model.qwen3_local import CONTEXT, GGUF_SHA256, LLAMA_REVISION, Qwen3Source
from lsteg.payload import normalize_secret, read_master_key
from lsteg.reporting.cover_review import CoverReview, review_cover
from lsteg.steg.compact_cover import (
    MAX_COVER_BYTES,
    InvalidCoverError,
    canonical_cover,
    decode_cover,
    encode_cover,
)
from lsteg.steg.ollama_direct import (
    OllamaDirectCapacityError,
    OllamaDirectDeterminismError,
)
from lsteg.steg.qwen3_profiles import CAMPUS, LIBRARY


@contextmanager
def server(executable: Path, model: Path) -> Iterator[http.client.HTTPConnection]:
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != GGUF_SHA256:
            raise ValueError("unexpected GGUF digest")
    env = os.environ.copy()
    folder = executable.parent
    cuda = folder / "cuda_v12"
    if (cuda / "ggml-cuda.dll").is_file():
        env["PATH"] = os.pathsep.join([str(cuda), str(folder), env["PATH"]])
        env["GGML_BACKEND_PATH"] = str(cuda / "ggml-cuda.dll")
    version = subprocess.run(
        [str(executable), "--version"],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=15,
    )
    if LLAMA_REVISION.encode() not in version.stdout:
        raise ValueError("unexpected llama-server revision")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        str(executable),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--offline",
        "--no-webui",
        "--no-slots",
        "-c",
        str(CONTEXT),
        "-np",
        "1",
        "-ngl",
        "99",
        "--cache-ram",
        "0",
        "--log-verbosity",
        "0",
    ]
    proc = subprocess.Popen(args, env=env)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("llama-server stopped during startup")
            try:
                conn.request("GET", "/health")
                response = conn.getresponse()
                response.read()
                if response.status == 200 and proc.poll() is None:
                    break
            except OSError:
                conn.close()
            time.sleep(0.3)
        else:
            raise TimeoutError("model load timeout")
        yield conn
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def restore(conn: http.client.HTTPConnection, data: bytes, key: bytes) -> str:
    text = canonical_cover(data)
    for profile in (LIBRARY, CAMPUS):
        if text.startswith(profile.prefix):
            return decode_cover(Qwen3Source(conn), profile, data, key)
    raise InvalidCoverError


def generate(
    conn: http.client.HTTPConnection, message: str, key: bytes, folder: Path, attempts: int
) -> int:
    profiles = (LIBRARY, CAMPUS)
    folder.mkdir(parents=True, exist_ok=False)
    reviews: list[tuple[str, CoverReview]] = []
    for index in range(attempts):
        profile = profiles[index % len(profiles)]
        try:
            data = encode_cover(Qwen3Source(conn), profile, message, key)
            if restore(conn, data, key) != message:
                raise InvalidCoverError
        except (InvalidCoverError, OllamaDirectCapacityError, OllamaDirectDeterminismError) as exc:
            print(f"{index + 1:02} skipped ({type(exc).__name__})", flush=True)
            continue
        path = folder / f"candidate-{index + 1:02}.txt"
        with path.open("xb") as f:
            f.write(data)
        reviews.append((path.name, review_cover(canonical_cover(data))))
    for name, review in sorted(reviews, key=lambda row: row[1].review_order):
        print(f"{name} exact match {review}")
    return 0 if reviews else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    encode = commands.add_parser("encode")
    encode.add_argument("--message-file", type=Path, required=True)
    encode.add_argument("--output-dir", type=Path, required=True)
    encode.add_argument("--attempts", type=int, choices=range(1, 13), default=2)
    decode = commands.add_parser("decode")
    decode.add_argument("--cover", type=Path, required=True)
    decode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    key = read_master_key(args.key_file)
    with server(args.server, args.model) as conn:
        if args.command == "encode":
            message = normalize_secret(args.message_file.read_bytes().decode("utf-8-sig"))
            return generate(conn, message, key, args.output_dir, args.attempts)
        try:
            with args.cover.open("rb") as f:
                restored = restore(conn, f.read(MAX_COVER_BYTES + 1), key)
        except InvalidCoverError:
            parser.exit(1, "No authenticated message.\n")
        with args.output.open("xb") as f:
            f.write(restored.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
