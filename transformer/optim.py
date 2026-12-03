"""Small JAX AdamW implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

Params = dict[str, Any]


@dataclass(frozen=True)
class AdamWConfig:
    lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 1e-2


def init_adamw(params: Params) -> dict[str, Any]:
    return {
        "step": jnp.asarray(0, dtype=jnp.int32),
        "m": jax.tree_util.tree_map(jnp.zeros_like, params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, params),
    }


def adamw_update(
    params: Params,
    grads: Params,
    state: dict[str, Any],
    config: AdamWConfig,
) -> tuple[Params, dict[str, Any]]:
    step = state["step"] + 1

    m = jax.tree_util.tree_map(
        lambda old, grad: config.beta1 * old + (1.0 - config.beta1) * grad,
        state["m"],
        grads,
    )
    v = jax.tree_util.tree_map(
        lambda old, grad: config.beta2 * old + (1.0 - config.beta2) * (grad * grad),
        state["v"],
        grads,
    )

    beta1_correction = 1.0 - config.beta1**step
    beta2_correction = 1.0 - config.beta2**step

    def update_param(param: jax.Array, m_value: jax.Array, v_value: jax.Array) -> jax.Array:
        m_hat = m_value / beta1_correction
        v_hat = v_value / beta2_correction
        update = m_hat / (jnp.sqrt(v_hat) + config.eps) + config.weight_decay * param
        return param - config.lr * update

    params = jax.tree_util.tree_map(update_param, params, m, v)
    return params, {"step": step, "m": m, "v": v}
