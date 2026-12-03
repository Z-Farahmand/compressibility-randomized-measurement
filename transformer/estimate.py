"""Estimate Fisher information from a transformer conditioned on Gamma and N."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from fisher_ed import estimate_exact_fisher
from fisher_transformer import estimate_n_transformer_fisher, tree_to_jax
from model import NConditionalTransformerConfig

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "transformer"
SYSTEM_SIZES = ("4", "6", "8", "10", "12", "14", "16")
GAMMAS = (
    "0.5", "0.55", "0.6", "0.65", "0.7", "0.75", "0.8", "0.85", "0.9", "0.95", "1.0",
    "1.05", "1.1", "1.15", "1.2", "1.25", "1.3", "1.35", "1.4", "1.45", "1.5",
)


def _parse_floats(values: list[str]) -> np.ndarray:
    parsed: list[float] = []
    for value in values:
        parsed.extend(float(part) for part in value.split(",") if part)
    return np.asarray(parsed, dtype=np.float64)


def _parse_ints(values: list[str]) -> list[int]:
    parsed: list[int] = []
    for value in values:
        parsed.extend(int(part) for part in value.split(",") if part)
    return parsed


def _load_checkpoint(path: str | Path):
    with Path(path).open("rb") as handle:
        checkpoint = pickle.load(handle)
    config = NConditionalTransformerConfig(**checkpoint["config"])
    params = tree_to_jax(checkpoint["params"])
    return params, config, checkpoint


def _write_csv(path: str | Path, rows: list[dict[str, float | int | str]], metadata: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = output.with_suffix(output.suffix + ".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    params, config, checkpoint = _load_checkpoint(args.checkpoint)
    gammas = _parse_floats(args.gammas)
    ns = _parse_ints(args.ns)

    rows: list[dict[str, float | int | str]] = []
    metadata: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "config": config.to_dict(),
        "gammas": gammas.tolist(),
        "ns": ns,
        "shots": args.shots,
        "exact_shots": args.exact_shots,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }

    for n_index, n in enumerate(ns):
        for gamma_index, gamma in enumerate(gammas):
            estimate = estimate_n_transformer_fisher(
                params,
                config,
                gamma=float(gamma),
                n=n,
                shots=args.shots,
                batch_size=args.batch_size,
                seed=args.seed + 1000 * n_index + gamma_index,
                temperature=args.temperature,
            )
            row = estimate.to_dict()
            row["n"] = n
            rows.append(row)
            print(
                f"source={row['source']} n={n} gamma={estimate.gamma:.12g} "
                f"fisher={estimate.fisher:.8g} stderr={estimate.stderr:.3g} "
                f"entropy={estimate.entropy:.8g} entropy_per_site={estimate.entropy_per_site:.8g} "
                f"mean_score={estimate.mean_score:.3g}"
            )

            if args.exact:
                exact = estimate_exact_fisher(
                    n=n,
                    gamma=float(gamma),
                    shots=args.exact_shots,
                    epsilon=args.epsilon,
                    j=args.j,
                    bc=args.bc,
                    seed=args.seed + 100_000 + 1000 * n_index + gamma_index,
                )
                exact_row = exact.to_dict()
                exact_row["n"] = n
                rows.append(exact_row)
                print(
                    f"source={exact_row['source']} n={n} gamma={exact.gamma:.12g} "
                    f"fisher={exact.fisher:.8g} stderr={exact.stderr:.3g} "
                    f"entropy={exact.entropy:.8g} entropy_per_site={exact.entropy_per_site:.8g} "
                    f"mean_score={exact.mean_score:.3g}"
                )

    _write_csv(args.output, rows, metadata)
    print(f"saved={args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, default=str(DATA_DIR / "run" / "best.pkl"))
    parser.add_argument("--output", type=str, default=str(DATA_DIR / "fisher_multi_n.csv"))
    parser.add_argument("--ns", nargs="+", default=list(SYSTEM_SIZES), help="System sizes, e.g. 4 6 8 or 4,6,8.")
    parser.add_argument("--gammas", nargs="+", default=list(GAMMAS))
    parser.add_argument("--shots", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--exact-shots", type=int, default=100_000)
    parser.add_argument("--epsilon", type=float, default=1e-3)
    parser.add_argument("--j", type=float, default=1.0)
    parser.add_argument("--bc", choices=["open", "periodic"], default="open")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
