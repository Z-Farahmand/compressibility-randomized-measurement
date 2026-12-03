"""Fisher estimators for the transformer conditioned on Gamma and N."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from fisher_ed import FisherEstimate
from model import NConditionalTransformerConfig, Params, log_prob, sample


def n_transformer_scores(
    params: Params,
    config: NConditionalTransformerConfig,
    tokens: jax.Array,
    gammas: jax.Array,
    ns: jax.Array,
    masks: jax.Array,
) -> jax.Array:
    """Return analytic ``d_gamma log p_theta(tokens | gamma, N)`` scores."""

    def single_score(token: jax.Array, gamma: jax.Array, n_value: jax.Array, mask: jax.Array) -> jax.Array:
        def scalar_log_prob(gamma_scalar: jax.Array) -> jax.Array:
            return log_prob(
                params,
                token[None, :],
                gamma_scalar[None],
                n_value[None],
                mask[None, :],
                config,
            )[0]

        return jax.grad(scalar_log_prob)(gamma)

    return jax.vmap(single_score)(tokens, gammas, ns, masks)


def estimate_n_transformer_fisher(
    params: Params,
    config: NConditionalTransformerConfig,
    *,
    gamma: float,
    n: int,
    shots: int,
    batch_size: int,
    seed: int,
    temperature: float = 1.0,
) -> FisherEstimate:
    score_fn = jax.jit(lambda x, g, n_values, m: n_transformer_scores(params, config, x, g, n_values, m))
    log_prob_fn = jax.jit(lambda x, g, n_values, m: log_prob(params, x, g, n_values, m, config))

    key = jax.random.PRNGKey(seed)
    score_squares = []
    scores = []
    surprises = []
    remaining = shots

    while remaining > 0:
        current = min(batch_size, remaining)
        key, sample_key = jax.random.split(key)
        gamma_batch = jnp.full((current,), gamma, dtype=jnp.float32)
        n_batch = jnp.full((current,), n, dtype=jnp.float32)
        tokens, masks = sample(params, sample_key, gamma_batch, n_batch, config, temperature=temperature)
        batch_scores = np.asarray(score_fn(tokens, gamma_batch, n_batch, masks))
        batch_log_probs = np.asarray(log_prob_fn(tokens, gamma_batch, n_batch, masks))
        scores.append(batch_scores)
        score_squares.append(batch_scores**2)
        surprises.append(-batch_log_probs)
        remaining -= current

    all_scores = np.concatenate(scores)
    all_score_squares = np.concatenate(score_squares)
    all_surprises = np.concatenate(surprises)
    fisher = float(np.mean(all_score_squares))
    stderr = float(np.std(all_score_squares, ddof=1) / np.sqrt(shots)) if shots > 1 else 0.0
    entropy = float(np.mean(all_surprises))
    entropy_stderr = float(np.std(all_surprises, ddof=1) / np.sqrt(shots)) if shots > 1 else 0.0

    return FisherEstimate(
        gamma=gamma,
        fisher=fisher,
        stderr=stderr,
        entropy=entropy,
        entropy_stderr=entropy_stderr,
        entropy_per_site=entropy / n,
        entropy_per_site_stderr=entropy_stderr / n,
        mean_score=float(np.mean(all_scores)),
        score_std=float(np.std(all_scores, ddof=1)) if shots > 1 else 0.0,
        shots=shots,
        source=f"transformer_n{n}",
    )


def tree_to_jax(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x), tree)
