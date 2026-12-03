"""Classical-shadow sampling from a state vector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUTCOME_LABELS: tuple[str, ...] = ("X+", "X-", "Y+", "Y-", "Z+", "Z-")


def _measurement_bra(basis: int, sign: int) -> np.ndarray:
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    if basis == 0:
        return np.asarray([inv_sqrt2, sign * inv_sqrt2], dtype=np.complex128)
    if basis == 1:
        return np.asarray([inv_sqrt2, -1j * sign * inv_sqrt2], dtype=np.complex128)
    if basis == 2:
        return (
            np.asarray([1.0, 0.0], dtype=np.complex128)
            if sign == 1
            else np.asarray([0.0, 1.0], dtype=np.complex128)
        )
    raise ValueError("basis must be 0 (X), 1 (Y), or 2 (Z)")


@dataclass(frozen=True)
class ShadowSamples:
    """Container for local classical-shadow measurement samples.

    ``tokens`` has shape ``(shots, n)`` and uses this vocabulary:

    - `0`: `X+`
    - `1`: `X-`
    - `2`: `Y+`
    - `3`: `Y-`
    - `4`: `Z+`
    - `5`: `Z-`
    """

    tokens: np.ndarray
    bases: np.ndarray
    signs: np.ndarray


@dataclass(frozen=True)
class StateMPS:
    """Open-boundary MPS tensors and right environments for exact sampling."""

    tensors: tuple[np.ndarray, ...]
    right_environments: tuple[np.ndarray, ...]

    @property
    def n(self) -> int:
        return len(self.tensors)


def token_to_basis_sign(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode six-outcome tokens into basis ids and signs."""

    tokens = np.asarray(tokens, dtype=np.uint8)
    bases = tokens // 2
    signs = np.where(tokens % 2 == 0, 1, -1).astype(np.int8)
    return bases, signs


def basis_sign_to_token(bases: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Encode basis ids and signs into six-outcome tokens."""

    bases = np.asarray(bases, dtype=np.uint8)
    signs = np.asarray(signs, dtype=np.int8)
    sign_bits = np.where(signs > 0, 0, 1).astype(np.uint8)
    return (2 * bases + sign_bits).astype(np.uint8)


def state_to_mps(
    state: np.ndarray,
    n: int,
    *,
    cutoff: float = 0.0,
    max_bond: int | None = None,
) -> StateMPS:
    """Convert a state vector to an exact left-to-right MPS by SVD."""

    state = np.asarray(state, dtype=np.complex128)
    dim = 1 << n
    if state.shape != (dim,):
        raise ValueError(f"state must have shape ({dim},), got {state.shape}")

    norm = np.linalg.norm(state)
    if norm == 0:
        raise ValueError("state norm must be nonzero")

    tensor = (state / norm).reshape((2,) * n).transpose(tuple(reversed(range(n))))
    theta = tensor.reshape(1, 2, *tensor.shape[1:])
    tensors: list[np.ndarray] = []

    for site in range(n - 1):
        left_dim = theta.shape[0]
        matrix = theta.reshape(left_dim * 2, -1)
        u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)

        keep = singular_values.shape[0]
        if cutoff > 0.0:
            keep = int(np.count_nonzero(singular_values > cutoff))
        if max_bond is not None:
            keep = min(keep, max_bond)
        keep = max(1, keep)

        u = u[:, :keep]
        singular_values = singular_values[:keep]
        vh = vh[:keep, :]

        tensors.append(u.reshape(left_dim, 2, keep))
        theta = (singular_values[:, None] * vh).reshape(keep, 2, *theta.shape[3:])

    tensors.append(theta.reshape(theta.shape[0], 2, 1))
    right_environments = _mps_right_environments(tensors)
    return StateMPS(tensors=tuple(tensors), right_environments=tuple(right_environments))


def _mps_right_environments(tensors: list[np.ndarray]) -> list[np.ndarray]:
    environments: list[np.ndarray] = [np.empty((0, 0), dtype=np.complex128) for _ in range(len(tensors) + 1)]
    environments[-1] = np.ones((1, 1), dtype=np.complex128)

    for site in range(len(tensors) - 1, -1, -1):
        tensor = tensors[site]
        environments[site] = np.einsum(
            "asb,bc,dsc->ad",
            tensor,
            environments[site + 1],
            tensor.conj(),
            optimize=True,
        )

    return environments


def _mps_branch_norm(beta: np.ndarray, environment: np.ndarray) -> np.ndarray:
    if beta.ndim == 1:
        return np.asarray(np.vdot(beta, environment @ beta).real)
    return np.einsum("bi,ij,bj->b", beta.conj(), environment, beta, optimize=True).real


def mps_shadow_log_prob(
    mps: StateMPS,
    tokens: np.ndarray,
    *,
    include_basis_probability: bool = True,
    probability_floor: float = 1e-300,
) -> float:
    """Return log probability of one shadow string using MPS contractions."""

    tokens = np.asarray(tokens, dtype=np.uint8)
    if tokens.shape != (mps.n,):
        raise ValueError(f"tokens must have shape ({mps.n},), got {tokens.shape}")

    alpha = np.ones(1, dtype=np.complex128)
    log_probability = -mps.n * np.log(3.0) if include_basis_probability else 0.0

    for site, token in enumerate(tokens):
        basis = int(token) // 2
        sign = 1 if int(token) % 2 == 0 else -1
        matrix = np.einsum(
            "asb,s->ab",
            mps.tensors[site],
            _measurement_bra(basis, sign),
            optimize=True,
        )
        beta = alpha @ matrix
        denominator = max(float(_mps_branch_norm(alpha, mps.right_environments[site])), probability_floor)
        numerator = max(float(_mps_branch_norm(beta, mps.right_environments[site + 1])), probability_floor)
        probability = numerator / denominator
        log_probability += np.log(max(probability, probability_floor))
        alpha = beta / np.sqrt(numerator)

    return float(log_probability)


def sample_shadows_mps(
    state: np.ndarray,
    n: int,
    shots: int,
    *,
    seed: int | None = None,
    batch_size: int = 8192,
    cutoff: float = 0.0,
    max_bond: int | None = None,
) -> ShadowSamples:
    """Sample randomized local Pauli measurements by MPS ancestral sampling."""

    if shots < 1:
        raise ValueError("shots must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    mps = state_to_mps(state, n, cutoff=cutoff, max_bond=max_bond)
    rng = np.random.default_rng(seed)
    tokens = np.empty((shots, n), dtype=np.uint8)

    for start in range(0, shots, batch_size):
        stop = min(start + batch_size, shots)
        current = stop - start
        alpha = np.ones((current, 1), dtype=np.complex128)

        for site in range(n):
            basis_choices = rng.integers(0, 3, size=current, dtype=np.uint8)
            p_plus = np.empty(current, dtype=np.float64)
            beta_plus = np.empty((current, mps.tensors[site].shape[2]), dtype=np.complex128)
            beta_minus = np.empty_like(beta_plus)

            for basis in range(3):
                mask = basis_choices == basis
                if not np.any(mask):
                    continue

                plus_matrix = np.einsum(
                    "asb,s->ab",
                    mps.tensors[site],
                    _measurement_bra(basis, 1),
                    optimize=True,
                )
                minus_matrix = np.einsum(
                    "asb,s->ab",
                    mps.tensors[site],
                    _measurement_bra(basis, -1),
                    optimize=True,
                )
                beta_plus[mask] = alpha[mask] @ plus_matrix
                beta_minus[mask] = alpha[mask] @ minus_matrix

            plus_norm = _mps_branch_norm(beta_plus, mps.right_environments[site + 1])
            minus_norm = _mps_branch_norm(beta_minus, mps.right_environments[site + 1])
            total_norm = np.maximum(plus_norm + minus_norm, 1e-300)
            p_plus[:] = np.clip(plus_norm / total_norm, 0.0, 1.0)

            plus_selected = rng.random(current) < p_plus
            signs = np.where(plus_selected, 1, -1).astype(np.int8)
            selected_norms = np.where(plus_selected, plus_norm, minus_norm)
            selected_norms = np.maximum(selected_norms, 1e-300)
            selected_beta = np.where(plus_selected[:, None], beta_plus, beta_minus)
            alpha = selected_beta / np.sqrt(selected_norms)[:, None]
            tokens[start:stop, site] = basis_sign_to_token(basis_choices, signs)

    bases, signs = token_to_basis_sign(tokens)
    return ShadowSamples(tokens=tokens, bases=bases, signs=signs)
