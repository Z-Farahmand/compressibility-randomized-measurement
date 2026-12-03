"""Train a JAX transformer conditioned on both Gamma and system size N."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from dataset import (
    MultiNShadowDataset,
    limit_indices,
    load_multi_n_shadow_data,
    split_indices_by_gamma_and_n,
)
from model import NConditionalTransformerConfig, forward, init_params, loss
from optim import AdamWConfig, adamw_update, init_adamw

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "transformer"
SYSTEM_SIZES = (4, 6, 8, 10, 12, 14, 16)
HOLDOUT_GAMMAS = ("0.75", "0.85", "0.95", "1.05", "1.15", "1.25")


def _parse_floats(values: list[str] | None) -> list[float]:
    if not values:
        return []
    parsed: list[float] = []
    for value in values:
        parsed.extend(float(part) for part in value.split(",") if part)
    return parsed


def _parse_ints(values: list[str] | None) -> list[int]:
    if not values:
        return []
    parsed: list[int] = []
    for value in values:
        parsed.extend(int(part) for part in value.split(",") if part)
    return parsed


def _to_numpy_tree(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def _first_replica(tree: Any) -> Any:
    def first_leaf(x):
        if hasattr(x, "addressable_shards"):
            return x.addressable_shards[0].data.squeeze(0)
        return x[0]

    return jax.tree_util.tree_map(first_leaf, tree)


def _replicated_scalar_to_float(value: Any) -> float:
    if hasattr(value, "addressable_shards"):
        return float(np.asarray(value.addressable_shards[0].data).reshape(-1)[0])
    return float(np.asarray(value).reshape(-1)[0])


def _device_put_replicated(tree: Any, devices: list[jax.Device]) -> Any:
    """Replacement for removed/deprecated ``jax.device_put_replicated``."""

    mesh = Mesh(np.asarray(devices), ("devices",))
    sharding = NamedSharding(mesh, P("devices"))
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(np.stack([np.asarray(x)] * len(devices)), sharding),
        tree,
    )


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def _shard(batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], num_devices: int):
    tokens, gammas, ns, masks = batch
    if tokens.shape[0] % num_devices != 0:
        raise ValueError("batch size must be divisible by number of devices")
    per_device = tokens.shape[0] // num_devices
    return (
        jnp.asarray(tokens.reshape(num_devices, per_device, tokens.shape[1])),
        jnp.asarray(gammas.reshape(num_devices, per_device)),
        jnp.asarray(ns.reshape(num_devices, per_device)),
        jnp.asarray(masks.reshape(num_devices, per_device, masks.shape[1])),
    )


def _make_train_step(config: NConditionalTransformerConfig, optim_config: AdamWConfig):
    def train_step(params, optim_state, tokens, gammas, ns, masks):
        value, grads = jax.value_and_grad(loss)(params, tokens, gammas, ns, masks, config)
        grads = jax.lax.pmean(grads, axis_name="devices")
        value = jax.lax.pmean(value, axis_name="devices")
        grad_norm = jnp.sqrt(
            sum(jnp.sum(leaf * leaf) for leaf in jax.tree_util.tree_leaves(grads))
        )
        params, optim_state = adamw_update(params, grads, optim_state, optim_config)
        return params, optim_state, value, grad_norm

    return jax.pmap(train_step, axis_name="devices")


def _make_eval_step(config: NConditionalTransformerConfig):
    @jax.jit
    def eval_step(params, tokens, gammas, ns, masks):
        logits = forward(params, tokens, gammas, ns, config)
        safe_tokens = jnp.clip(tokens, 0, config.vocab_size - 1)
        labels = jax.nn.one_hot(safe_tokens, config.vocab_size)
        token_losses = -jnp.sum(labels * jax.nn.log_softmax(logits, axis=-1), axis=-1)
        return jnp.sum(token_losses * masks), jnp.sum(masks)

    return eval_step


def _evaluate(params, dataset: MultiNShadowDataset, config: NConditionalTransformerConfig, batch_size: int):
    if len(dataset) == 0:
        return float("nan"), float("nan")

    eval_step = _make_eval_step(config)
    total_loss = 0.0
    total_tokens = 0.0
    for tokens, gammas, ns, masks in dataset.batches(batch_size=batch_size, shuffle=False, seed=0):
        loss_sum, token_count = eval_step(
            params,
            jnp.asarray(tokens),
            jnp.asarray(gammas),
            jnp.asarray(ns),
            jnp.asarray(masks),
        )
        total_loss += float(loss_sum)
        total_tokens += float(token_count)

    nll = total_loss / total_tokens
    return nll, float(np.exp(nll))


def train(args: argparse.Namespace) -> None:
    data = load_multi_n_shadow_data(args.data)
    holdout_gammas = _parse_floats(args.holdout_gammas)
    holdout_ns = _parse_ints(args.holdout_ns)
    train_indices, val_indices, heldout_indices = split_indices_by_gamma_and_n(
        data.gammas,
        data.ns,
        holdout_gammas=holdout_gammas,
        holdout_ns=holdout_ns,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    train_indices = limit_indices(train_indices, args.max_train_samples, args.seed + 1)
    val_indices = limit_indices(val_indices, args.max_val_samples, args.seed + 2)
    heldout_indices = limit_indices(heldout_indices, args.max_heldout_samples, args.seed + 3)

    gamma_mean = float(data.gammas[train_indices].mean())
    gamma_std = float(data.gammas[train_indices].std()) or 1.0
    n_mean = float(data.ns[train_indices].mean())
    n_std = float(data.ns[train_indices].std()) or 1.0

    config = NConditionalTransformerConfig(
        max_positions=data.max_n,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        gamma_mean=gamma_mean,
        gamma_std=gamma_std,
        n_mean=n_mean,
        n_std=n_std,
    )
    optim_config = AdamWConfig(lr=args.lr, weight_decay=args.weight_decay)

    devices = jax.devices()
    if args.num_devices is not None:
        devices = devices[: args.num_devices]
    num_devices = len(devices)
    if num_devices < 1:
        raise RuntimeError("no JAX devices found")
    if args.batch_size % num_devices != 0:
        raise ValueError(f"--batch-size must be divisible by num_devices={num_devices}")

    train_dataset = MultiNShadowDataset(data, train_indices)
    val_dataset = MultiNShadowDataset(data, val_indices)
    heldout_dataset = MultiNShadowDataset(data, heldout_indices)

    params = init_params(jax.random.PRNGKey(args.seed), config)
    optim_state = init_adamw(params)
    replicated_params = _device_put_replicated(params, devices)
    replicated_optim = _device_put_replicated(optim_state, devices)
    train_step = _make_train_step(config, optim_config)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    best_path = output_dir / "best.pkl"
    last_path = output_dir / "last.pkl"

    run_metadata = {
        "data": [str(path) for path in args.data],
        "unique_gammas": data.unique_gammas.tolist(),
        "unique_ns": data.unique_ns.tolist(),
        "holdout_gammas": holdout_gammas,
        "holdout_ns": holdout_ns,
        "train_samples": int(len(train_dataset)),
        "val_samples": int(len(val_dataset)),
        "heldout_samples": int(len(heldout_dataset)),
        "config": config.to_dict(),
        "optimizer": optim_config.__dict__,
        "backend": "jax_pmap",
        "devices": [str(device) for device in devices],
        "global_batch_size": args.batch_size,
        "per_device_batch_size": args.batch_size // num_devices,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
    print(json.dumps(run_metadata, indent=2))

    best_score = float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        running_loss = 0.0
        running_tokens = 0.0
        grad_norms = []

        for batch in train_dataset.batches(
            batch_size=args.batch_size,
            shuffle=True,
            seed=args.seed + epoch,
            drop_last=True,
        ):
            tokens, gammas, ns, masks = _shard(batch, num_devices)
            replicated_params, replicated_optim, value, grad_norm = train_step(
                replicated_params,
                replicated_optim,
                tokens,
                gammas,
                ns,
                masks,
            )
            token_count = float(np.sum(np.asarray(batch[3])))
            running_loss += _replicated_scalar_to_float(value) * token_count
            running_tokens += token_count
            grad_norms.append(_replicated_scalar_to_float(grad_norm))

        params_for_eval = _first_replica(replicated_params)
        train_nll = running_loss / running_tokens
        val_nll, val_ppl = _evaluate(params_for_eval, val_dataset, config, args.eval_batch_size)
        heldout_nll, heldout_ppl = _evaluate(params_for_eval, heldout_dataset, config, args.eval_batch_size)

        metrics = {
            "epoch": epoch,
            "train_nll": train_nll,
            "train_ppl": float(np.exp(train_nll)),
            "val_nll": val_nll,
            "val_ppl": val_ppl,
            "heldout_nll": heldout_nll,
            "heldout_ppl": heldout_ppl,
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else float("nan"),
            "seconds": time.time() - start,
        }
        with metrics_path.open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")

        checkpoint = {
            "params": _to_numpy_tree(params_for_eval),
            "optimizer_state": _to_numpy_tree(_first_replica(replicated_optim)),
            "config": config.to_dict(),
            "metadata": run_metadata,
            "metrics": metrics,
            "model_type": "n_conditional_transformer",
        }
        _save_checkpoint(last_path, checkpoint)

        score = heldout_nll if np.isfinite(heldout_nll) else val_nll
        if score < best_score:
            best_score = score
            _save_checkpoint(best_path, checkpoint)

        print(
            f"epoch={epoch} train_nll={train_nll:.6f} val_nll={val_nll:.6f} "
            f"heldout_nll={heldout_nll:.6f} seconds={metrics['seconds']:.1f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        nargs="+",
        default=[str(DATA_DIR / "samples" / f"shadows_n{n}_open_500000_step0.05.npz") for n in SYSTEM_SIZES],
        help="Shadow `.npz` files for different N.",
    )
    parser.add_argument("--output-dir", type=str, default=str(DATA_DIR / "run"))
    parser.add_argument("--holdout-gammas", nargs="*", default=list(HOLDOUT_GAMMAS))
    parser.add_argument("--holdout-ns", nargs="*", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=100_000)
    parser.add_argument("--max-heldout-samples", type=int, default=100_000)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=12288)
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--num-devices", type=int, default=None, help="Use the first K visible JAX devices.")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
