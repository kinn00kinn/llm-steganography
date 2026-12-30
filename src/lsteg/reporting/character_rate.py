"""Ideal entropy per visible character on a fixed multiset of model contexts.

This is an offline relaxation. It never supplies probabilities to a codec.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Context:
    lengths: tuple[int, ...]
    log2_p: tuple[float, ...]
    actual: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.lengths or any(type(n) is not int or n < 1 for n in self.lengths):
            raise ValueError("positive character counts required")
        if len(self.lengths) != len(self.log2_p) or len(self.lengths) != len(self.actual):
            raise ValueError("candidate count mismatch")
        if any(not math.isfinite(x) or x > 0 for x in self.log2_p) or not math.isclose(
            sum(math.exp2(x) for x in self.log2_p), 1.0, abs_tol=1e-12
        ):
            raise ValueError("invalid reference log probabilities")
        if any(not 0 <= q <= 1 for q in self.actual) or not math.isclose(sum(self.actual), 1.0):
            raise ValueError("invalid observed table")


@dataclass(frozen=True)
class Rate:
    entropy: float
    divergence: float
    steps_per_char: float


@dataclass(frozen=True)
class Optimum:
    alpha: float
    slope: float
    rate: Rate


@dataclass(frozen=True)
class Feedback:
    """One-step projected dual update for a fixed target and reference cost."""

    target: float
    cost: float
    multiplier: float
    step: int = 1

    @classmethod
    def start(cls, target: float, fit: Optimum) -> Feedback:
        if not 0 < fit.alpha <= 1 or not 0 < target <= fit.rate.entropy:
            raise ValueError("expected a feasible positive target with finite multiplier")
        return cls(target, fit.rate.divergence, 1 / fit.alpha - 1)

    def policy(self) -> tuple[float, float]:
        alpha = 1 / (1 + self.multiplier)
        return alpha, (1 - alpha) * self.target - alpha * self.cost

    def observe(self, row: Context, *, horizon: int | None = None) -> Feedback:
        if horizon is not None and horizon < 1:
            raise ValueError("expected positive horizon")
        rate = evaluate((row,))
        deficit = (self.target - rate.entropy) / rate.steps_per_char
        # The v4 support has at most 16 symbols, hence H <= 4 bits per step.
        change = deficit / (4 * math.sqrt(horizon or self.step))
        return Feedback(self.target, self.cost, max(0.0, self.multiplier + change), self.step + 1)


def evaluate(rows: tuple[Context, ...], policy: tuple[float, float] | None = None) -> Rate:
    """Pool bits and expected characters before dividing. None uses observed tables."""
    if not rows:
        raise ValueError("empty context collection")
    length = entropy = cross = 0.0
    for row in rows:
        weights = row.actual
        if policy is not None:
            alpha, slope = policy
            scores = [alpha * x - slope * n for x, n in zip(row.log2_p, row.lengths, strict=True)]
            maximum = max(scores)
            weights = tuple(math.exp2(score - maximum) for score in scores)
        total = sum(weights)
        for weight, n, log_p in zip(weights, row.lengths, row.log2_p, strict=True):
            q = weight / total
            if q > 0:
                length += q * n
                entropy -= q * math.log2(q)
                cross -= q * log_p
    return Rate(entropy / length, max(0.0, cross - entropy) / length, len(rows) / length)


def frontier(rows: tuple[Context, ...], alpha: float) -> Optimum:
    """Maximize ((1-alpha) H - alpha KL) / L by fractional programming."""
    if not 0 <= alpha <= 1:
        raise ValueError("expected alpha in [0,1]")
    slope = 0.0
    for _ in range(64):
        rate = evaluate(rows, (alpha, slope))
        value = (1 - alpha) * rate.entropy - alpha * rate.divergence
        if abs(value - slope) < 1e-12:
            return Optimum(alpha, slope, rate)
        slope = value
    raise ArithmeticError("fractional objective did not converge")


def least_divergence(rows: tuple[Context, ...], target: float) -> Optimum | None:
    """Minimize KL/char subject to H/char >= target. None means infeasible."""
    if not math.isfinite(target) or target < 0:
        raise ValueError("invalid rate target")
    reference = frontier(rows, 1.0)
    if reference.rate.entropy >= target:
        return reference
    best = frontier(rows, 0.0)
    if best.rate.entropy < target:
        return None
    upper = 1.0
    for _ in range(28):
        trial = frontier(rows, (best.alpha + upper) / 2)
        if trial.rate.entropy >= target:
            best = trial
        else:
            upper = trial.alpha
    return best
