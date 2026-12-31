"""Exhaust the supported chat block counts, including the parity position."""

from itertools import combinations

import pytest

from lsteg.coding.erasure import restore_blocks, with_parity


@pytest.mark.parametrize("count", range(6, 25))
def test_every_missing_position_and_pair(count: int) -> None:
    data = bytes(range((count - 1) * 7))
    blocks = with_parity(data, 7)
    assert len(blocks) == count
    assert b"".join(blocks[:-1]) == data
    assert restore_blocks(blocks, 7) == data
    for i in range(count):
        erased = (*blocks[:i], None, *blocks[i + 1 :])
        assert restore_blocks(erased, 7) == data
        for invalid in (
            blocks[i][1:],
            blocks[i] + b"\0",
            bytes([blocks[i][0] ^ 1]) + blocks[i][1:],
        ):
            with pytest.raises(ValueError):
                restore_blocks((*blocks[:i], invalid, *blocks[i + 1 :]), 7)
    for a, b in combinations(range(count), 2):
        pair = tuple(None if i in {a, b} else block for i, block in enumerate(blocks))
        with pytest.raises(ValueError):
            restore_blocks(pair, 7)
