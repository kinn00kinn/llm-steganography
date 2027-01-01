"""Independent Web Crypto interop using the project's integer Range Coder."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from lsteg.coding import FrequencyTable, map_bytes_to_symbols, recover_bytes_from_symbols
from lsteg.payload.keys import generate_master_key
from lsteg.steg.mapping import keyed_candidate_permutation

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "pages/data/chat-v1.json"
REVISION = "924ac365156ffc04bd9fdef6f665f8d05e2ffe19aba636652eb0ed530b38479c"
PROFILE = f"lsteg/chat-v1/{REVISION}".encode()
TABLE = FrequencyTable.uniform(4)


def test_chat_assets_are_pinned() -> None:
    assert sha256(MODEL.read_bytes()).hexdigest() == REVISION
    script = (ROOT / "pages/chat.js").read_bytes()
    codec = (ROOT / "pages/chat-codec.js").read_bytes()
    worker = (ROOT / "pages/chat-receiver.js").read_bytes()
    assert REVISION in codec.decode()
    codec_url = f"./chat-codec.js?v={sha256(codec).hexdigest()[:12]}"
    assert codec_url in script.decode() and codec_url in worker.decode()
    assert f"./chat-receiver.js?v={sha256(worker).hexdigest()[:12]}" in script.decode()
    for source in (codec.decode(), worker.decode()):
        assert "lengthSamples" not in source and "ゴイゴイスー" not in source
        assert "document." not in source
    html = (ROOT / "index.html").read_text(encoding="utf8")
    assert f"./pages/chat.js?v={sha256(script).hexdigest()[:12]}" in html
    assert 'id="chat-status"' in html
    assert "LLM 推論なし" in html
    assert 'id="chat-verify"' in html
    assert 'id="situations"' not in html
    assert 'id="chat"' in html and 'id="chat-restore"' in html
    assert "固定の4択" in html and "自由入力と Qwen3 はPC版" in html


@pytest.fixture
def node() -> str:
    executable = shutil.which("node")
    if not executable:
        if os.environ.get("CI"):
            pytest.fail("Node.js is required for the Pages verification job")
        pytest.skip("Install Node.js 24 to verify the browser demo")
    return executable


def test_chat_browser_suite(node: str) -> None:
    subprocess.run([node, "--test", "tests/pages/chat.test.mjs"], cwd=ROOT, check=True, timeout=60)


def _derive(master: bytes, purpose: bytes, profile: bytes = PROFILE) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=profile, info=purpose).derive(master)


def _sentences(slots: list[list[str]], symbols: tuple[int, ...]) -> list[str]:
    parts = [slot[symbol] for slot, symbol in zip(slots, symbols, strict=True)]
    return ["".join(parts[i : i + 8]) for i in range(0, len(parts), 8)]


def _parse(text: str, slots: list[list[str]]) -> list[int] | None:
    if not slots:
        return [] if not text else None
    for index, word in enumerate(slots[0]):
        if text.startswith(word):
            tail = _parse(text[len(word) :], slots[1:])
            if tail is not None:
                return [index, *tail]
    return None


def _slots(steg: bytes) -> list[list[str]]:
    slots: list[list[str]] = []
    for row in json.loads(MODEL.read_bytes()):
        for group in row[1:]:
            order, _ = keyed_candidate_permutation(
                range(4), TABLE, stego_key=steg, position=len(slots), context_token_ids=()
            )
            slots.append([group.split("|")[i] for i in order])

    return slots


def test_browser_and_python_exchange_only_key_and_sentences(node: str) -> None:
    master = generate_master_key()
    aes = AESGCM(_derive(master, b"encryption"))
    slots = _slots(_derive(master, b"steganography"))
    nonce = os.urandom(12)
    frame = nonce + aes.encrypt(nonce, "17時半".encode(), PROFILE)
    outgoing = _sentences(slots, map_bytes_to_symbols(frame, TABLE))
    # Pipe a fresh key in memory. Never pass key material via argv or files.
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            """
            import fs from 'node:fs';
            import {loadModel, encode, decode} from './pages/chat.js';
            const model = await loadModel(fs.readFileSync('pages/data/chat-v1.json'));
            const [key, messages] = JSON.parse(fs.readFileSync(0, 'utf8'));
            const master = Uint8Array.from(key);
            if (await decode(messages, master, model) !== '17時半') throw Error('mismatch');
            process.stdout.write(JSON.stringify(await encode('南口', master, model)));
            """,
        ],
        input=json.dumps([list(master), outgoing]).encode(),
        cwd=ROOT,
        stdout=subprocess.PIPE,
        check=True,
        timeout=30,
    )
    symbols = []
    for i, text in enumerate(json.loads(result.stdout)):
        ids = _parse(text, slots[i * 8 : i * 8 + 8])
        assert ids is not None
        symbols.extend(ids)
    assert len(symbols) == 144
    recovered = recover_bytes_from_symbols(symbols, 36, TABLE)
    assert aes.decrypt(recovered[:12], recovered[12:], PROFILE) == "南口".encode().ljust(8, b"\0")


def test_extended_example_authenticates_both_parts_in_python(node: str) -> None:
    master = generate_master_key()
    profile = f"lsteg/chat-v2/{REVISION}".encode()
    aes = AESGCM(_derive(master, b"encryption", profile))
    slots = _slots(_derive(master, b"steganography", profile))
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            """
            import fs from 'node:fs';
            import {loadModel, lengthSamples, encodeExample} from './pages/chat.js';
            import {openingChoices} from './pages/chat-codec.js';
            const model = await loadModel(fs.readFileSync('pages/data/chat-v1.json'));
            const key = fs.readFileSync(0);
            const sent = await encodeExample(lengthSamples.at(-1).text, key, model);
            const opening = await openingChoices(key, model, "chat-v2");
            process.stdout.write(JSON.stringify([sent, opening]));
            """,
        ],
        input=master,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        check=True,
        timeout=30,
    )
    messages, opening = json.loads(result.stdout)
    assert opening == slots[0]
    assert len(messages) == 189
    symbols = []
    for i, text in enumerate(messages):
        start = i % 18 * 8
        ids = _parse(text, slots[start : start + 8])
        assert ids is not None
        symbols.extend(ids)
    frame = recover_bytes_from_symbols(symbols, 378, TABLE)
    assert frame[:12] != frame[330:342]
    assert frame[12:14] == (0x8000 | 300).to_bytes(2)
    assert frame[342:344] == (18).to_bytes(2)
    first = aes.decrypt(frame[:12], frame[14:330], profile + frame[12:14])
    second = aes.decrypt(frame[330:342], frame[344:], profile + frame[314:330] + frame[342:344])
    assert (first + second).decode() == (
        "新潟にいくしかないってことでしょ？はい。長袖がいります。そんな暇ないです。"  # noqa: RUF001
        "お願いします、長袖を取りに行かせてください。そんな暇ないです、すぐに向かいましょう。"
        "じゃあユニクロ寄ってください。いやそんな暇はないです。"
    )
