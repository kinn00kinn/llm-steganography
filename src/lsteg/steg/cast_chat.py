"""Cast chat v1. One role per independent 56-bit reply, including parity."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from math import ceil

from lsteg.coding import FrequencyTable, map_bytes_to_symbols, recover_bytes_from_symbols
from lsteg.coding.erasure import restore_blocks, with_parity
from lsteg.model.qwen3_local import CONTEXT
from lsteg.payload import (
    COMPACT_FIXED_OVERHEAD,
    PayloadCodecError,
    decode_compact_secure_text_payload,
    derive_keys,
    encode_compact_secure_text_payload,
)
from lsteg.payload.compact_crypto import compact_frame_size, dense_frame_size
from lsteg.steg.cast_script import GIVEN, PATTERNS, ROLES, SURNAMES
from lsteg.steg.compact_cover import InvalidCoverError
from lsteg.steg.mapping import keyed_candidate_permutation
from lsteg.steg.ollama_direct import (
    OllamaCandidateSource,
    OllamaDirectCapacityError,
    OllamaDirectDeterminismError,
    render_qwen25_raw_prompt,
)
from lsteg.steg.whitening import xor_whiten

REVISION = "qwen3-cast-chat-v1"
WIDTH = 7
_TABLES = tuple(FrequencyTable.uniform(n) for n in (128, 64) * 4 + (16,))
_MIN_ROWS = ceil(COMPACT_FIXED_OVERHEAD / WIDTH) + 1


@dataclass(frozen=True, slots=True)
class Role:
    family: tuple[str, ...]
    given: tuple[str, ...]


def rows_for(secret: str) -> int:
    count = ceil(compact_frame_size(secret, dense=True) / WIDTH) + 1
    if count > len(ROLES):
        raise OllamaDirectCapacityError("too many roles")
    return count


def _rank(
    source: OllamaCandidateSource, question: str, words: tuple[str, ...], *, given: bool
) -> tuple[str, ...]:
    prompt = render_qwen25_raw_prompt(
        "日本の学園漫画の登場人物に、実在しそうな名前をつける。",
        question + "候補を一つ、漢字のフルネームだけで。 /no_think",
        assistant_prefix="<think>\n\n</think>\n\n「" + ("山田　" if given else ""),
    )
    previous = None
    for _ in range(4):
        reply = source.next_token_candidates(
            prompt, top_logprobs=20, num_ctx=CONTEXT, keep_alive="30m"
        )
        # Project the model's ranked spellings onto the first kanji. Preserve
        # lexicon order inside an initial and for words outside the shortlist.
        rank: dict[str, int] = {}
        for candidate in reply.candidates:
            if candidate.token:
                rank.setdefault(candidate.token[0], len(rank))
        if len(rank.keys() & {word[0] for word in words}) < 8:
            raise OllamaDirectCapacityError("insufficient name candidates")
        ordered = tuple(sorted(words, key=lambda word: rank.get(word[0], len(rank))))
        if ordered == previous:
            return ordered
        previous = ordered
    raise OllamaDirectDeterminismError("name selection did not settle")


def cast_tables(
    source: OllamaCandidateSource, count: int, progress: Callable[[int], None] | None = None
) -> tuple[Role, ...]:
    """Build a public, model-dependent table without a key, plaintext or prior replies."""
    if not _MIN_ROWS <= count <= len(ROLES):
        raise InvalidCoverError
    result = []
    for question, gender in ROLES[:count]:
        result.append(
            Role(
                _rank(source, question, SURNAMES, given=False),
                _rank(source, question, GIVEN[gender], given=True),
            )
        )
        if progress:
            progress(len(result))
    return tuple(result)


def _frequency(position: int, _: Sequence[int]) -> FrequencyTable:
    return _TABLES[position]


def _alphabet(role: Role, row: int, pos: int, chosen: list[str], key: bytes) -> tuple[str, ...]:
    table = _TABLES[pos]
    candidates: tuple[str, ...]
    if pos == 8:
        candidates = PATTERNS
    else:
        names = role.given if pos % 2 else role.family
        candidates = tuple(w for w in names if w not in chosen)[: table.symbol_count]
    order, _ = keyed_candidate_permutation(
        range(len(candidates)),
        table,
        stego_key=key,
        position=row * len(_TABLES) + pos,
        context_token_ids=(0x43415354, 1),
    )
    return tuple(candidates[i] for i in order)


def _render(block: bytes, role: Role, row: int, key: bytes) -> str:
    parts: list[str] = []
    for pos, idx in enumerate(map_bytes_to_symbols(block, _frequency)):
        parts.append(_alphabet(role, row, pos, parts, key)[idx])
    names = "、".join(parts[i] + parts[i + 1] for i in range(0, 8, 2))
    return parts[-1].format(names)


def parse_reply(text: str) -> tuple[str, ...]:
    for pattern in PATTERNS:
        head, tail = pattern.split("{}")
        if len(text) != len(head) + 19 + len(tail):
            continue
        if not text.startswith(head) or not text.endswith(tail):
            continue
        names = text[len(head) : len(head) + 19].split("、")
        if len(names) == 4 and all(len(name) == 4 for name in names):
            return (*(part for name in names for part in (name[:2], name[2:])), pattern)
    raise InvalidCoverError


def _read(text: str, role: Role, row: int, key: bytes) -> bytes:
    parts: list[str] = []
    symbols = []
    for pos, word in enumerate(parse_reply(text)):
        alphabet = _alphabet(role, row, pos, parts, key)
        if word not in alphabet:
            raise InvalidCoverError
        symbols.append(alphabet.index(word))
        parts.append(word)
    return recover_bytes_from_symbols(symbols, WIDTH, _frequency)


def encode_cast(tables: tuple[Role, ...], secret: str, master: bytes) -> tuple[str, ...]:
    if len(tables) < rows_for(secret):
        raise OllamaDirectCapacityError("missing roles")
    frame = encode_compact_secure_text_payload(secret, master, dense=True).frame
    key = derive_keys(master).steganography
    data = xor_whiten(frame + bytes(-len(frame) % WIDTH), key)
    return tuple(
        _render(block, tables[i], i, key) for i, block in enumerate(with_parity(data, WIDTH))
    )


def _open(blocks: tuple[bytes | None, ...], master: bytes, key: bytes) -> str:
    try:
        padded = xor_whiten(restore_blocks(blocks, WIDTH), key)
        size = dense_frame_size(padded[:2])
        if len(padded) != size + (-size % WIDTH) or any(padded[size:]):
            raise InvalidCoverError
        return decode_compact_secure_text_payload(padded[:size], master, dense=True)
    except (PayloadCodecError, ValueError):
        raise InvalidCoverError from None


def decode_cast(
    tables: tuple[Role, ...], messages: tuple[str, ...], master: bytes, *, recover: bool = False
) -> str:
    """Strict by default. Recovery tries one absent row, never edits a received line."""
    n = len(messages)
    if not _MIN_ROWS - int(recover) <= n <= min(len(ROLES), len(tables)):
        raise InvalidCoverError
    key = derive_keys(master).steganography

    @cache
    def block(index: int, row: int) -> bytes | None:
        try:
            return _read(messages[index], tables[row], row, key)
        except InvalidCoverError:
            return None

    def attempt(gap: int | None) -> str:
        rows: list[bytes | None] = []
        for i in range(n):
            value = block(i, i + int(gap is not None and i >= gap))
            if value is None:
                raise InvalidCoverError
            rows.append(value)
        if gap is not None:
            rows.insert(gap, None)
        return _open(tuple(rows), master, key)

    try:
        return attempt(None)
    except InvalidCoverError:
        if not recover or n >= min(len(ROLES), len(tables)):
            raise
    results = []
    for gap in range(n + 1):
        try:
            results.append(attempt(gap))
        except InvalidCoverError:
            continue
    if len(results) != 1:
        raise InvalidCoverError
    return results[0]
