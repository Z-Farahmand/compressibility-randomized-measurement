"""Entropy and Fisher-information estimator for the exact shadow distribution."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from shadow import mps_shadow_log_prob, sample_shadows_mps, state_to_mps
from tfim import TFIMParams, ground_state


@dataclass(frozen=True)
class FisherEstimate:
    gamma: float
    fisher: float
    stderr: float
    entropy: float
    entropy_stderr: float
    entropy_per_site: float
    entropy_per_site_stderr: float
    mean_score: float
    score_std: float
    shots: int
    source: str

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def estimate_exact_fisher(
    *,
    n: int,
    gamma: float,
    shots: int,
    epsilon: float,
    j: float,
    bc: str,
    seed: int,
) -> FisherEstimate:
    """Estimate exact classical Fisher information by ED sampling.

    This samples exact shadow outcomes at ``gamma`` and computes the score
    with a centered finite difference of exact log probabilities.
    """

    params = TFIMParams(n=n, gamma=gamma, j=j, bc=bc)  # type: ignore[arg-type]
    _, state = ground_state(params)
    samples = sample_shadows_mps(state, n, shots, seed=seed).tokens
    mps = state_to_mps(state, n)

    params_plus = TFIMParams(n=n, gamma=gamma + epsilon, j=j, bc=bc)  # type: ignore[arg-type]
    params_minus = TFIMParams(n=n, gamma=gamma - epsilon, j=j, bc=bc)  # type: ignore[arg-type]
    _, state_plus = ground_state(params_plus)
    _, state_minus = ground_state(params_minus)
    mps_plus = state_to_mps(state_plus, n)
    mps_minus = state_to_mps(state_minus, n)

    scores = np.empty(shots, dtype=np.float64)
    surprises = np.empty(shots, dtype=np.float64)
    for index, tokens in enumerate(samples):
        surprises[index] = -mps_shadow_log_prob(mps, tokens)
        log_plus = mps_shadow_log_prob(mps_plus, tokens)
        log_minus = mps_shadow_log_prob(mps_minus, tokens)
        scores[index] = (log_plus - log_minus) / (2.0 * epsilon)

    score_squares = scores**2
    fisher = float(np.mean(score_squares))
    stderr = float(np.std(score_squares, ddof=1) / np.sqrt(shots)) if shots > 1 else 0.0
    entropy = float(np.mean(surprises))
    entropy_stderr = float(np.std(surprises, ddof=1) / np.sqrt(shots)) if shots > 1 else 0.0

    return FisherEstimate(
        gamma=gamma,
        fisher=fisher,
        stderr=stderr,
        entropy=entropy,
        entropy_stderr=entropy_stderr,
        entropy_per_site=entropy / n,
        entropy_per_site_stderr=entropy_stderr / n,
        mean_score=float(np.mean(scores)),
        score_std=float(np.std(scores, ddof=1)) if shots > 1 else 0.0,
        shots=shots,
        source="exact_ed_finite_difference",
    )
