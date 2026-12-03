"""Generate shadow samples of TFIM ground states over a scan of the transverse field."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from shadow import OUTCOME_LABELS, sample_shadows_mps
from tfim import TFIMParams, ground_state

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "transformer"


def _gamma_grid(start: float, stop: float, step: float) -> np.ndarray:
    if step <= 0:
        raise ValueError("gamma step must be positive")
    count = int(np.floor((stop - start) / step + 0.5)) + 1
    if count < 1:
        raise ValueError("gamma stop must be greater than or equal to gamma start")
    return start + step * np.arange(count)


def _save_shadow_file(
    output: Path,
    *,
    samples: np.ndarray,
    gammas: np.ndarray,
    energies: np.ndarray,
    n: int,
    j: float,
    bc: str,
    seed: int | None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        samples=samples,
        gammas=gammas,
        energies=energies,
        n=n,
        j=j,
        bc=bc,
        seed=-1 if seed is None else seed,
        outcome_labels=np.asarray(OUTCOME_LABELS),
        hamiltonian="H = -J sum_i Z_i Z_{i+1} - gamma sum_i X_i",
        token_encoding="0:X+, 1:X-, 2:Y+, 3:Y-, 4:Z+, 5:Z-",
    )


def sample_scan(args: argparse.Namespace) -> None:
    gammas = _gamma_grid(args.gamma_start, args.gamma_stop, args.gamma_step)
    all_samples = np.empty((len(gammas), args.shots, args.n), dtype=np.uint8)
    energies = np.empty(len(gammas), dtype=np.float64)
    previous_state = None

    rng = np.random.default_rng(args.seed)
    seeds = rng.integers(0, np.iinfo(np.uint32).max, size=len(gammas), dtype=np.uint32)

    for gamma_index, gamma in enumerate(gammas):
        params = TFIMParams(n=args.n, gamma=float(gamma), j=args.j, bc=args.bc)
        energy, state = ground_state(
            params,
            tol=args.tol,
            maxiter=args.maxiter,
            v0=previous_state,
        )
        previous_state = state
        samples = sample_shadows_mps(
            state,
            args.n,
            args.shots,
            seed=int(seeds[gamma_index]),
            batch_size=args.sample_batch_size,
        )
        all_samples[gamma_index] = samples.tokens
        energies[gamma_index] = energy
        print(f"gamma={gamma:.12g} ground_energy={energy:.16g} shots={args.shots}")

    if args.output is None:
        output = DATA_DIR / "samples" / f"shadows_n{args.n}_{args.bc}_{args.shots}_step{args.gamma_step}.npz"
    else:
        output = Path(args.output)
    _save_shadow_file(
        output,
        samples=all_samples,
        gammas=gammas,
        energies=energies,
        n=args.n,
        j=args.j,
        bc=args.bc,
        seed=args.seed,
    )
    print(f"saved={output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True, help="Number of spins.")
    parser.add_argument("--j", type=float, default=1.0, help="Ising coupling.")
    parser.add_argument("--bc", choices=["open", "periodic"], default="open")
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--maxiter", type=int, default=None)
    parser.add_argument("--gamma-start", type=float, default=0.5)
    parser.add_argument("--gamma-stop", type=float, default=1.5)
    parser.add_argument("--gamma-step", type=float, default=0.05)
    parser.add_argument("--shots", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sample-batch-size", type=int, default=8192)
    parser.add_argument("--output", type=str, default=None)
    return parser


def main() -> None:
    sample_scan(build_parser().parse_args())


if __name__ == "__main__":
    main()
