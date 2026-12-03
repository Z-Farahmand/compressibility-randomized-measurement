"""Pure-JAX autoregressive transformer conditioned on Gamma and system size N."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import jax
import jax.numpy as jnp

Params = dict[str, Any]


@dataclass(frozen=True)
class NConditionalTransformerConfig:
    max_positions: int
    vocab_size: int = 6
    pad_token: int = 6
    bos_token: int = 7
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    gamma_mean: float = 1.0
    gamma_std: float = 1.0
    n_mean: float = 10.0
    n_std: float = 4.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _xavier(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    fan_in = shape[-2] if len(shape) >= 2 else shape[0]
    fan_out = shape[-1]
    scale = jnp.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-scale, maxval=scale)


def _normal(key: jax.Array, shape: tuple[int, ...], scale: float = 0.02) -> jax.Array:
    return scale * jax.random.normal(key, shape)


def _layer_norm(x: jax.Array, scale: jax.Array, bias: jax.Array, eps: float = 1e-5) -> jax.Array:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    variance = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return scale * (x - mean) * jax.lax.rsqrt(variance + eps) + bias


def init_params(key: jax.Array, config: NConditionalTransformerConfig) -> Params:
    keys = iter(jax.random.split(key, 8 + 6 * config.n_layers))
    params: Params = {
        "token_embedding": _normal(next(keys), (config.vocab_size + 2, config.d_model)),
        "position_embedding": _normal(next(keys), (config.max_positions, config.d_model)),
        "gamma_w1": _xavier(next(keys), (1, config.d_model)),
        "gamma_b1": jnp.zeros((config.d_model,)),
        "gamma_w2": _xavier(next(keys), (config.d_model, config.d_model)),
        "gamma_b2": jnp.zeros((config.d_model,)),
        "n_w1": _xavier(next(keys), (1, config.d_model)),
        "n_b1": jnp.zeros((config.d_model,)),
        "n_w2": _xavier(next(keys), (config.d_model, config.d_model)),
        "n_b2": jnp.zeros((config.d_model,)),
        "layers": [],
        "final_ln_scale": jnp.ones((config.d_model,)),
        "final_ln_bias": jnp.zeros((config.d_model,)),
        "output_w": _xavier(next(keys), (config.d_model, config.vocab_size)),
        "output_b": jnp.zeros((config.vocab_size,)),
    }

    for _ in range(config.n_layers):
        params["layers"].append(
            {
                "attn_ln_scale": jnp.ones((config.d_model,)),
                "attn_ln_bias": jnp.zeros((config.d_model,)),
                "qkv_w": _xavier(next(keys), (config.d_model, 3 * config.d_model)),
                "qkv_b": jnp.zeros((3 * config.d_model,)),
                "attn_out_w": _xavier(next(keys), (config.d_model, config.d_model)),
                "attn_out_b": jnp.zeros((config.d_model,)),
                "ff_ln_scale": jnp.ones((config.d_model,)),
                "ff_ln_bias": jnp.zeros((config.d_model,)),
                "ff_w1": _xavier(next(keys), (config.d_model, config.d_ff)),
                "ff_b1": jnp.zeros((config.d_ff,)),
                "ff_w2": _xavier(next(keys), (config.d_ff, config.d_model)),
                "ff_b2": jnp.zeros((config.d_model,)),
            }
        )
    return params


def _attention(x: jax.Array, layer: Params, config: NConditionalTransformerConfig) -> jax.Array:
    batch, length, width = x.shape
    head_dim = width // config.n_heads

    qkv = jnp.einsum("btd,df->btf", x, layer["qkv_w"]) + layer["qkv_b"]
    query, key, value = jnp.split(qkv, 3, axis=-1)
    query = query.reshape(batch, length, config.n_heads, head_dim).transpose(0, 2, 1, 3)
    key = key.reshape(batch, length, config.n_heads, head_dim).transpose(0, 2, 1, 3)
    value = value.reshape(batch, length, config.n_heads, head_dim).transpose(0, 2, 1, 3)

    scores = jnp.einsum("bhid,bhjd->bhij", query, key) / jnp.sqrt(float(head_dim))
    causal = jnp.triu(jnp.ones((length, length), dtype=bool), k=1)
    scores = jnp.where(causal[None, None, :, :], -1.0e9, scores)
    weights = jax.nn.softmax(scores, axis=-1)
    context = jnp.einsum("bhij,bhjd->bhid", weights, value)
    context = context.transpose(0, 2, 1, 3).reshape(batch, length, width)
    return jnp.einsum("btd,df->btf", context, layer["attn_out_w"]) + layer["attn_out_b"]


def forward(
    params: Params,
    tokens: jax.Array,
    gammas: jax.Array,
    ns: jax.Array,
    config: NConditionalTransformerConfig,
) -> jax.Array:
    """Return logits with shape ``(batch, max_positions, vocab_size)``."""

    batch, length = tokens.shape
    bos = jnp.full((batch, 1), config.bos_token, dtype=jnp.int32)
    shifted = jnp.concatenate([bos, tokens[:, :-1]], axis=1)
    shifted = jnp.clip(shifted, 0, config.bos_token)

    gamma_scaled = ((gammas.astype(jnp.float32) - config.gamma_mean) / max(config.gamma_std, 1e-8))[:, None]
    n_scaled = ((ns.astype(jnp.float32) - config.n_mean) / max(config.n_std, 1e-8))[:, None]

    gamma_hidden = jax.nn.silu(gamma_scaled @ params["gamma_w1"] + params["gamma_b1"])
    gamma_embedding = gamma_hidden @ params["gamma_w2"] + params["gamma_b2"]
    n_hidden = jax.nn.silu(n_scaled @ params["n_w1"] + params["n_b1"])
    n_embedding = n_hidden @ params["n_w2"] + params["n_b2"]

    x = (
        params["token_embedding"][shifted]
        + params["position_embedding"][jnp.arange(length)][None, :, :]
        + gamma_embedding[:, None, :]
        + n_embedding[:, None, :]
    )

    for layer in params["layers"]:
        attn_input = _layer_norm(x, layer["attn_ln_scale"], layer["attn_ln_bias"])
        x = x + _attention(attn_input, layer, config)
        ff_input = _layer_norm(x, layer["ff_ln_scale"], layer["ff_ln_bias"])
        ff = jax.nn.gelu(ff_input @ layer["ff_w1"] + layer["ff_b1"])
        ff = ff @ layer["ff_w2"] + layer["ff_b2"]
        x = x + ff

    x = _layer_norm(x, params["final_ln_scale"], params["final_ln_bias"])
    return x @ params["output_w"] + params["output_b"]


def loss(
    params: Params,
    tokens: jax.Array,
    gammas: jax.Array,
    ns: jax.Array,
    masks: jax.Array,
    config: NConditionalTransformerConfig,
) -> jax.Array:
    logits = forward(params, tokens, gammas, ns, config)
    labels = jax.nn.one_hot(jnp.clip(tokens, 0, config.vocab_size - 1), config.vocab_size)
    token_losses = -jnp.sum(labels * jax.nn.log_softmax(logits, axis=-1), axis=-1)
    return jnp.sum(token_losses * masks) / jnp.maximum(jnp.sum(masks), 1.0)


def log_prob(
    params: Params,
    tokens: jax.Array,
    gammas: jax.Array,
    ns: jax.Array,
    masks: jax.Array,
    config: NConditionalTransformerConfig,
) -> jax.Array:
    logits = forward(params, tokens, gammas, ns, config)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    safe_tokens = jnp.clip(tokens, 0, config.vocab_size - 1)
    gathered = jnp.take_along_axis(log_probs, safe_tokens[..., None], axis=-1)[..., 0]
    return jnp.sum(gathered * masks, axis=-1)


def sample(
    params: Params,
    key: jax.Array,
    gammas: jax.Array,
    ns: jax.Array,
    config: NConditionalTransformerConfig,
    *,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Sample padded strings and masks from ``p(tokens | gamma, N)``."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")

    batch = gammas.shape[0]
    tokens = jnp.full((batch, config.max_positions), config.pad_token, dtype=jnp.int32)
    masks = (jnp.arange(config.max_positions)[None, :] < ns[:, None]).astype(jnp.float32)

    for position in range(config.max_positions):
        key, subkey = jax.random.split(key)
        logits = forward(params, tokens, gammas, ns, config)[:, position, :] / temperature
        draw = jax.random.categorical(subkey, logits, axis=-1)
        active = position < ns
        tokens = tokens.at[:, position].set(jnp.where(active, draw, config.pad_token))

    return tokens, masks
