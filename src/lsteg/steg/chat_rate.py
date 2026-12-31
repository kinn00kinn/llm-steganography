"""Protocol v6. Update only from confirmed v4 integer tables, once per payload step."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from lsteg.coding.frequencies import FrequencyTable

_TARGET_BITS = 656
_HORIZON = 450
_COST = Decimal("0.16376603060535455")
_INITIAL = Decimal("0.5926931478990376")
_QUANTUM = Decimal("0.000000000001")


class ChatRate:
    """Each fresh sender or receiver starts with the same public calibration."""

    def __init__(self) -> None:
        self._multiplier = _INITIAL

    def __call__(self, tokens: list[bytes], table: FrequencyTable) -> FrequencyTable:
        sizes = [len(token.decode("utf-8")) for token in tokens]
        if not sizes or min(sizes) < 1 or len(sizes) != table.symbol_count:
            raise ValueError("invalid chat alphabet")
        # Do not depend on the caller's precision, rounding or transient GPU logits.
        with localcontext(Context(prec=32, rounding=ROUND_HALF_EVEN)):
            log2 = Decimal(2).ln()
            target = Decimal(_TARGET_BITS) / _HORIZON
            alpha = 1 / (1 + self._multiplier)
            slope = (1 - alpha) * target - alpha * _COST
            # Invert the temperature and length term after v4 quantization.
            # A common log-normalizer cancels when the weights are normalized.
            weights = []
            for count, size in zip(table.frequencies, sizes, strict=True):
                base = Decimal("1.82") * Decimal(count).ln() + Decimal("0.8") * (size - 1)
                weights.append((alpha * base - slope * log2 * size).exp())
            total = table.total
            normalizer = sum(weights)
            shares = [w * (total - len(weights)) / normalizer for w in weights]
            counts = [1 + int(x) for x in shares]
            order = sorted(range(len(counts)), key=lambda i: (counts[i] - shares[i], i))
            for i in order[: total - sum(counts)]:
                counts[i] += 1
            deficit = Decimal(0)
            for count, size in zip(counts, sizes, strict=True):
                q = Decimal(count) / total
                deficit += q * (target * size + q.ln() / log2)
            updated = self._multiplier + deficit / (4 * Decimal(_HORIZON).sqrt())
            self._multiplier = max(Decimal(0), updated).quantize(_QUANTUM)
            return FrequencyTable(counts)
