"""Check analytic rate bounds, feedback direction and the public numerical study."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from lsteg.reporting.character_rate import Context, Feedback, evaluate, frontier, least_divergence

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "pages/data/character-contexts.json"
DIGEST = "a919d78120806ef13bd95b0b620006e1225646d70a689a53e57320ed17e85ca3"
BINARY = Context((1, 2), (-1.0, -1.0), (0.5, 0.5))


def test_unequal_cost_capacity_and_pooled_denominator() -> None:
    # W^-1 + W^-2 = 1 for the one-state noiseless channel.
    golden = math.log2((1 + math.sqrt(5)) / 2)
    assert frontier((BINARY,), 0).rate.entropy == pytest.approx(golden, abs=1e-11)
    assert frontier((BINARY,), 1).rate.entropy == pytest.approx(2 / 3)
    assert least_divergence((BINARY,), 0.70) is None
    free = least_divergence((BINARY,), 0.5)
    assert free is not None and free.rate.divergence == 0
    assert evaluate((BINARY, replace(BINARY, lengths=(3, 4)))).entropy == pytest.approx(2 / 5)


def test_lagrangian_optimum_dominates_grid_and_meets_target() -> None:
    biased = Context((1, 1), (math.log2(0.9), math.log2(0.1)), (0.6, 0.4))
    rows = (BINARY, biased)
    fit = least_divergence(rows, 0.7)
    assert fit is not None
    assert fit.rate.entropy == pytest.approx(0.7, abs=1e-7)
    a = fit.alpha
    assert 0 < a < 1
    for i in range(21):
        for j in range(21):
            rate = evaluate(
                (
                    replace(BINARY, actual=(i / 20, 1 - i / 20)),
                    replace(biased, actual=(j / 20, 1 - j / 20)),
                )
            )
            assert (1 - a) * rate.entropy - a * rate.divergence <= fit.slope + 1e-11
    assert evaluate(rows, (a, fit.slope)) == fit.rate


def test_feedback_uses_the_previous_table_and_limits_early_updates() -> None:
    fit = least_divergence((BINARY,), 0.68)
    assert fit is not None
    start = Feedback.start(0.68, fit)
    assert start.policy() == pytest.approx((fit.alpha, fit.slope), abs=1e-7)
    fast = start.observe(BINARY)
    slow = start.observe(BINARY, horizon=450)
    assert start.multiplier < slow.multiplier < fast.multiplier
    assert slow.step == 2
    assert start.observe(replace(BINARY, lengths=(1, 1))).multiplier < start.multiplier
    assert replace(start, multiplier=0).observe(replace(BINARY, lengths=(1, 1))).multiplier == 0
    with pytest.raises(ValueError):
        start.observe(BINARY, horizon=0)


def test_invalid_support_or_objective_fails_closed() -> None:
    with pytest.raises(ValueError):
        replace(BINARY, lengths=(0, 1))
    with pytest.raises(ValueError):
        replace(BINARY, log2_p=(-1.0, -2.0))
    with pytest.raises(ValueError):
        replace(BINARY, actual=(math.nan, 0.5))
    with pytest.raises(ValueError):
        evaluate(())
    with pytest.raises(ValueError):
        frontier((BINARY,), 1.1)
    with pytest.raises(ValueError):
        least_divergence((BINARY,), math.inf)


def test_published_character_rate_study() -> None:
    assert sha256(TABLES.read_bytes()).hexdigest() == DIGEST
    result = json.loads(
        subprocess.check_output(
            [sys.executable, "scripts/analyze_char_rate.py"], cwd=ROOT, timeout=60
        )
    )
    html = (ROOT / "records.html").read_text(encoding="utf-8").split('id="character-rate"', 1)[1]
    section = html.split("</details>", 1)[0]
    assert "./pages/data/character-contexts.json" in section
    assert result["bits"]["48"] == 656 and result["bits"]["100"] == 1048
    study = result["embedded"]
    assert study["positions"] == 376
    assert study["v4"]["entropy"] == pytest.approx(1.566535, abs=1e-6)
    optimum = study["match_v4"]["rate"]
    assert 0 < 1 - optimum["divergence"] / study["v4"]["divergence"] < 0.002
    for key in ("48_in_450", "48_in_500", "100_in_500"):
        n, limit = key.split("_in_")
        target = result["bits"][n] / int(limit)
        assert study[key]["rate"]["entropy"] == pytest.approx(target, abs=1e-7)
        assert f"{target:.3f}" in section
    for pair in result["holdout"]:
        for key in ("v4", "horizon"):
            assert f"{656 / pair[key]['entropy']:.0f}字" in section
            assert f"{pair[key]['divergence']:.3f}" in section
        assert pair["feedback"]["divergence"] > pair["v4"]["divergence"]
        assert pair["fixed"]["entropy"] < 656 / 500 < pair["horizon"]["entropy"] < 656 / 450
