"""Single-erasure parity for fixed-width blocks. This code provides no integrity."""

from __future__ import annotations

from functools import reduce
from operator import xor


def parity(blocks: tuple[bytes, ...]) -> bytes:
    if not blocks or not blocks[0] or any(len(b) != len(blocks[0]) for b in blocks):
        raise ValueError("expected equal non-empty blocks")
    return bytes(reduce(xor, column) for column in zip(*blocks, strict=True))


def with_parity(data: bytes, width: int) -> tuple[bytes, ...]:
    if not data or width <= 0 or len(data) % width:
        raise ValueError("expected complete blocks")
    blocks = tuple(data[i : i + width] for i in range(0, len(data), width))
    return (*blocks, parity(blocks))


def restore_blocks(blocks: tuple[bytes | None, ...], width: int) -> bytes:
    """None marks one erased position, including a lost parity block."""
    known = tuple(b for b in blocks if b is not None)
    if (
        width <= 0
        or len(blocks) < 2
        or len(known) < len(blocks) - 1
        or any(len(b) != width for b in known)
    ):
        raise ValueError("invalid erasure payload")
    remainder = parity(known)
    if len(known) == len(blocks) and any(remainder):
        raise ValueError("invalid parity")
    return b"".join(b if b is not None else remainder for b in blocks[:-1])
