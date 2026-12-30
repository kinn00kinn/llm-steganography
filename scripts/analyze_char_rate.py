"""Compare the v4 integer tables with a continuous fixed-context relaxation."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

from lsteg.local.samples import SAMPLES
from lsteg.reporting.character_rate import (
    Context,
    Feedback,
    Optimum,
    evaluate,
    frontier,
    least_divergence,
)
from lsteg.steg.compact_cover import transport_bits
from lsteg.steg.ollama_direct import _quantize_weights
from lsteg.steg.qwen3_chat import BRIEF_PROFILE

ROOT = Path(__file__).resolve().parents[1]
MODES = ("embedded", "neutral", "sampled")


def context(table: dict) -> Context:
    weights = [math.exp(x) for x in table["scores"]]
    total = sum(weights)
    counts = table["frequencies"]
    if sum(counts) != BRIEF_PROFILE.config.frequency_total or min(counts) < 1:
        raise ValueError("expected v4 integer frequencies")
    return Context(
        tuple(table["lengths"]),
        tuple(math.log2(w / total) for w in weights),
        tuple(k / sum(counts) for k in counts),
    )


def load(path: Path | None, scenes: Path | None) -> dict[str, list[tuple[Context, ...]]]:
    study = json.loads((ROOT / "pages/data/reply-study.json").read_bytes())
    published = json.loads((ROOT / "pages/data/character-contexts.json").read_bytes())
    modes = MODES if path else ("embedded",)
    groups: dict[str, list[tuple[Context, ...]]] = {mode: [] for mode in (*modes, "scenes")}
    records = published
    if path:
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        if [r for r in records if r["mode"] == "embedded"] != published:
            raise ValueError("replayed tables differ from published tables")
    if scenes:
        records.extend(json.loads(line) for line in scenes.read_bytes().splitlines())
    for row in records:
        mode, index = row["mode"], row["index"]
        if index != len(groups[mode]):
            raise ValueError("out of order within condition")
        data = study["scenes"][index] if mode == "scenes" else study["replies"][index][mode]
        tables = tuple(context(t) for t in row["tables"])
        rate = evaluate(tables)
        if (
            len(tables) != data["steps"]
            or round(len(tables) * rate.entropy / rate.steps_per_char, 6) != data["entropy"]
        ):
            raise ValueError("published study mismatch")
        groups[mode].append(tables)
    if any(len(groups[m]) != 32 for m in modes) or len(groups["scenes"]) != (24 if scenes else 0):
        raise ValueError("incomplete data")
    return groups


def compare(rows: tuple[Context, ...], targets: dict[str, float]) -> dict:
    actual = evaluate(rows)
    result = {
        "positions": len(rows),
        "reference": asdict(frontier(rows, 1).rate),
        "v4": asdict(actual),
        "ceiling": asdict(frontier(rows, 0).rate),
    }
    for name, target in {"match_v4": actual.entropy, **targets}.items():
        optimal = least_divergence(rows, target)
        result[name] = asdict(optimal) if optimal else None
    return result


def reweight(row: Context, alpha: float, slope: float) -> Context:
    total = BRIEF_PROFILE.config.frequency_total
    weights = [
        math.exp2(alpha * p - slope * n) for p, n in zip(row.log2_p, row.lengths, strict=True)
    ]
    frequencies = _quantize_weights(weights, total=total)
    return replace(row, actual=tuple(x / total for x in frequencies))


def transfer(rows: tuple[Context, ...], fit: Optimum, target: float) -> dict:
    """Reweight a frozen support, including integer rounding. Never rerank or refilter."""
    fixed = tuple(reweight(row, fit.alpha, fit.slope) for row in rows)

    def simulate(horizon: int | None) -> dict:
        state = Feedback.start(target, fit)
        dynamic = []
        for row in rows:
            updated = reweight(row, *state.policy())
            dynamic.append(updated)
            state = state.observe(updated, horizon=horizon)
        return asdict(evaluate(tuple(dynamic)))

    return {
        "v4": asdict(evaluate(rows)),
        "fixed": asdict(evaluate(fixed)),
        "feedback": simulate(None),
        "horizon": simulate(450),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="?", type=Path, help="Optional full Qwen3 replay")
    parser.add_argument("--scenes", type=Path)
    args = parser.parse_args()
    groups = load(args.tables, args.scenes)
    bits = {k: transport_bits(v, BRIEF_PROFILE) for k, v in SAMPLES.items()}
    targets = {f"{n}_in_{c}": bits[n] / c for n, c in [("48", 500), ("48", 450), ("100", 500)]}
    out: dict[str, object] = {"bits": bits}
    for mode in MODES if args.tables else ("embedded",):
        rows = tuple(t for reply in groups[mode] for t in reply)
        out[mode] = compare(rows, targets)
    # Fit on the first two synthetic conversations. Report the other two independently.
    train = tuple(t for reply in groups["embedded"][:16] for t in reply)
    fit = least_divergence(train, targets["48_in_450"])
    if fit is None:
        raise ValueError("target outside training support")
    out["fit"] = asdict(fit)
    out["holdout"] = [
        transfer(
            tuple(t for reply in groups["embedded"][i : i + 8] for t in reply),
            fit,
            targets["48_in_450"],
        )
        for i in (16, 24)
    ]
    out["scenes"] = [
        asdict(evaluate(tuple(t for reply in groups["scenes"][i : i + 3] for t in reply)))
        for i in range(0, len(groups["scenes"]), 3)
    ]
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
