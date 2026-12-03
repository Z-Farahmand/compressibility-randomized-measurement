import os

import numpy as np
from scipy.sparse import kron, eye, csr_matrix
from scipy.sparse.linalg import eigsh

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'fisher_information'))


# =========================
# Pauli matrices (sparse)
# =========================
_SX = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
_SZ = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
_I2 = eye(2, format="csr")


def _kron_op(op, site, N):
    """Embed a single-site operator `op` at `site` in an N-site Hilbert space."""
    ops = [_I2] * N
    ops[site] = op
    result = ops[0]
    for o in ops[1:]:
        result = kron(result, o, format="csr")
    return result


def tfim_hamiltonian(N, h):
    """
    Sparse 2^N x 2^N Hamiltonian for the 1D TFIM with PBC:
        H = -sum_i Z_i Z_{i+1} - h * sum_i X_i
    """
    dim = 2 ** N
    H = csr_matrix((dim, dim), dtype=float)

    for i in range(N):
        H -= _kron_op(_SZ, i, N) @ _kron_op(_SZ, (i + 1) % N, N)
        H -= h * _kron_op(_SX, i, N)

    return H


def ground_state_ed(N, h):
    """
    Return (energy, wavefunction) for the ground state via Lanczos.
    """
    H = tfim_hamiltonian(N, h)
    E, V = eigsh(H, k=1, which="SA")
    psi = V[:, 0]

    # Fix overall sign convention
    if psi[np.argmax(np.abs(psi))] < 0:
        psi = -psi

    return float(E[0]), psi


def probs_ed(N, h):
    """
    Born probabilities in the computational basis:
        p(x) = |psi_0(x)|^2
    """
    _, psi = ground_state_ed(N, h)
    p = psi**2
    p /= p.sum()
    return p


def cfi(N, h, dh=1e-4):
    """
    Classical Fisher Information estimated by central finite differences:
        F_cl(h) = sum_x (dp/dh)^2 / p(x)
    """
    p0 = probs_ed(N, h)
    pp = probs_ed(N, h + dh)
    pm = probs_ed(N, h - dh)

    dp = (pp - pm) / (2.0 * dh)
    mask = p0 > 1e-14
    return float(np.sum(dp[mask] ** 2 / p0[mask]))


def compute_cfi_vs_L(L_size, h_values, dh=1e-4):
    """
    Compute CFI for each L in L_size over all h in h_values.

    Returns
    -------
    results : dict
        results[L] = np.array of CFI values for that L across h_values
    """
    results = {}

    for N in L_size:
        print(f"\nComputing CFI for N = {N}")
        vals = []
        for h in h_values:
            val = cfi(N, h, dh=dh)
            vals.append(val)
            print(f"  h = {h:.3f}, CFI = {val:.8f}")
        results[N] = np.array(vals)

    return results


if __name__ == "__main__":
    # System sizes
    L_size = np.arange(5, 18)

    # Field grid
    h_values = np.linspace(0.6, 2, 80)

    # Finite-difference step
    dh = 1e-4

    # Compute
    cfi_data = compute_cfi_vs_L(L_size, h_values, dh=dh)

    # Convert to array if needed:
    # rows -> L_size index, cols -> h_values index
    cfi_matrix = np.array([cfi_data[L] for L in L_size])

    # Save numerical data
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez(
        os.path.join(DATA_DIR, "Quantum_Fisher_vs_h.npz"),
        L_size=L_size,
        h_values=h_values,
        cfi_matrix=cfi_matrix,
    )
