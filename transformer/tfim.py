"""Matrix-free transverse-field Ising model operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

BoundaryCondition = Literal["open", "periodic"]


@dataclass(frozen=True)
class TFIMParams:
    """Parameters for the 1D transverse-field Ising model.

    The Hamiltonian convention is

        H = -J sum_i Z_i Z_{i+1} - gamma sum_i X_i.

    The computational basis is the Z basis, with bit value 0 mapped to
    Z eigenvalue +1 and bit value 1 mapped to Z eigenvalue -1.
    """

    n: int
    gamma: float
    j: float = 1.0
    bc: BoundaryCondition = "open"

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be at least 1")
        if self.bc not in {"open", "periodic"}:
            raise ValueError("bc must be 'open' or 'periodic'")

    @property
    def dim(self) -> int:
        return 1 << self.n


def tfim_diagonal(params: TFIMParams) -> np.ndarray:
    """Return the diagonal ZZ energy for every computational basis state."""

    indices = np.arange(params.dim, dtype=np.uint64)
    diag = np.zeros(params.dim, dtype=np.float64)

    for site in range(params.n - 1):
        same = ((indices >> site) & 1) == ((indices >> (site + 1)) & 1)
        diag += np.where(same, -params.j, params.j)

    if params.bc == "periodic" and params.n > 1:
        same = (indices & 1) == ((indices >> (params.n - 1)) & 1)
        diag += np.where(same, -params.j, params.j)

    return diag


def tfim_matvec(
    vector: np.ndarray,
    params: TFIMParams,
    diagonal: np.ndarray | None = None,
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the TFIM Hamiltonian to ``vector`` without building ``H``.

    Optional ``diagonal`` and ``indices`` arguments are cached arrays used by
    ``make_tfim_linear_operator`` to avoid repeated allocations.
    """

    vector = np.asarray(vector)
    if vector.shape != (params.dim,):
        raise ValueError(f"vector must have shape ({params.dim},), got {vector.shape}")

    if diagonal is None:
        diagonal = tfim_diagonal(params)
    if indices is None:
        indices = np.arange(params.dim, dtype=np.uint64)

    result = diagonal * vector
    for site in range(params.n):
        result = result - params.gamma * vector[indices ^ np.uint64(1 << site)]

    return result


def make_tfim_linear_operator(
    params: TFIMParams,
    dtype: np.dtype | type = np.float64,
) -> LinearOperator:
    """Create a Lanczos-compatible matrix-free TFIM linear operator."""

    diagonal = tfim_diagonal(params).astype(dtype, copy=False)
    indices = np.arange(params.dim, dtype=np.uint64)

    def matvec(vector: np.ndarray) -> np.ndarray:
        return tfim_matvec(vector, params, diagonal=diagonal, indices=indices)

    return LinearOperator(
        shape=(params.dim, params.dim),
        matvec=matvec,
        dtype=np.dtype(dtype),
    )


def ground_state(
    params: TFIMParams,
    *,
    tol: float = 1e-10,
    maxiter: int | None = None,
    v0: np.ndarray | None = None,
    return_vector: bool = True,
) -> tuple[float, np.ndarray] | float:
    """Compute the TFIM ground-state energy and optionally the eigenvector."""

    operator = make_tfim_linear_operator(params)
    values, vectors = eigsh(
        operator,
        k=1,
        which="SA",
        tol=tol,
        maxiter=maxiter,
        v0=v0,
    )
    energy = float(values[0])

    if not return_vector:
        return energy

    state = np.asarray(vectors[:, 0], dtype=np.float64)
    state /= np.linalg.norm(state)

    largest = int(np.argmax(np.abs(state)))
    if state[largest] < 0:
        state = -state

    return energy, state
