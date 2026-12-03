"""
Exact S_RM/N, C_N^2, Q_MW, I_RM, S_EE and the two lower bounds of S_RM/N of
Haar-random and random product states (Pauli-6 measurement on every qubit).

    python exact_measures.py

Reads the states written by random_states.py in <repo>/data/random_states/ and
writes, with tag = haar or sep (product):

    exact_{tag}_N={N}_Nstates=1000.npy    (1000, 8)
        S_RM/N, C_N^2, Q_MW, I_RM, S_EE, Q_cond, 1st bound, 2nd bound

Entropies and bounds are in nats; the two bounds are lower bounds on S_RM/N.
I_RM and S_EE are for the cut between the first N/2 qubits (A) and the other
N/2 (B). Existing files are never overwritten.
"""

import os
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'random_states'))

N_LIST   = [2, 4, 6, 8]
N_STATES = 1000

# The six single-qubit vectors of the Pauli6 measurement: the +/- eigenstates
# of X, Y and Z. The measurement operators are M_k = (1/3) |v_k><v_k|.
_s = 1.0 / np.sqrt(2.0)
V = np.array([[_s, _s], [_s, -_s],            # +X, -X
              [_s, 1j * _s], [_s, -1j * _s],  # +Y, -Y
              [1.0, 0.0], [0.0, 1.0]],        # +Z, -Z
             dtype=np.complex128)

# Rows <v_k| / sqrt(3). Applied to one qubit, B turns a state into the six
# unnormalized post-measurement states; their squared norms are the outcome
# probabilities (the 1/3 is the probability of choosing the basis).
B = V.conj() / np.sqrt(3.0)


# --- Exact S_RM, I_RM and the two lower bounds: all 6^N outcome probabilities ---

def shannon(p):
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def exact_values(psi, N):
    """(S_RM/N, I_RM, Q_cond, 1st bound, 2nd bound) of one state.

    Entropies in nats; S_RM/N and the two bounds are per qubit. The qubits are
    measured in the order 0, 1, ..., N-1, where qubit j is axis j of
    psi.reshape((2,) * N).
    """
    # T[h] = unnormalized state of qubits j, ..., N-1 after the record h of the
    # qubits 0, ..., j-1; shape (records, qubit j, remaining qubits).
    T = np.asarray(psi, dtype=np.complex128).reshape(1, 2, -1)
    q_sum = 0.0
    for j in range(N):
        # Qubit j before it is measured, for every record h of the earlier qubits:
        rho = np.einsum('hir,hkr->hik', T, T.conj())      # unnormalized 2x2 density matrix
        p_h = np.real(rho[:, 0, 0] + rho[:, 1, 1])        # p(h) = its trace
        tr2 = np.sum(np.abs(rho) ** 2, axis=(1, 2))       # trace of its square
        ok = p_h > 0
        # p(h) * 2 (1 - Tr rho^2) with the normalized rho = rho / p(h); it lies in [0, p(h)]
        q_sum += float(np.sum(np.clip(2.0 * (p_h[ok] - tr2[ok] / p_h[ok]), 0.0, p_h[ok])))
        # Measure qubit j: every record splits into 6.
        T = np.einsum('ki,hir->hkr', B, T)
        if j < N - 1:
            T = T.reshape(T.shape[0] * 6, 2, -1)

    p = (np.abs(T) ** 2).reshape((6,) * N)                # p(x) for all 6^N outcome strings; axis j = qubit j
    s_ab = shannon(p.ravel())
    half_a, half_b = tuple(range(N // 2)), tuple(range(N // 2, N))
    i_rm = shannon(p.sum(axis=half_b).ravel()) + shannon(p.sum(axis=half_a).ravel()) - s_ab

    q_cond = q_sum / N
    bound_1 = np.log(3.0) + (2.0 + q_cond) / 3.0 * np.log(2.0)
    bound_2 = -np.log(float(np.sum(p * p))) / N
    return s_ab / N, i_rm, q_cond, bound_1, bound_2


# --- Half-chain entanglement entropy ---

def compute_entanglement_entropy(psi_data, N):
    """S_EE = -sum_i s_i^2 log s_i^2, s_i = Schmidt values of the cut A | B."""
    NA = N // 2
    NB = N - NA
    psi_mat = jnp.array(psi_data).reshape(2**NA, 2**NB)
    sv      = jnp.linalg.svd(psi_mat, compute_uv=False)
    probs   = jnp.clip(sv**2, 1e-300, None)
    return float(-jnp.sum(probs * jnp.log(probs)))


# --- Exact squared multipartite concurrence ---

def compute_exact_concurrence_sq(psi_data, N):
    """C_N^2 = 2^(2-N) * sum over the 2^N - 2 nontrivial subsets A of (1 - Tr[rho_A^2])."""
    psi = np.asarray(psi_data, dtype=np.complex128).reshape(-1)
    if psi.size != 2 ** N:
        raise ValueError(f"Expected a state vector of length 2^{N} = {2 ** N}, got {psi.size}.")
    norm = np.linalg.norm(psi)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("The state vector must have a finite, nonzero norm.")
    psi_tensor = (psi / norm).reshape((2,) * N)

    # A and its complement have the same purity: each pair is computed once
    # (qubit 0 is kept out of A) and counted twice.
    mixedness_sum = 0.0
    for mask in range(1, 2 ** (N - 1)):
        A      = tuple(q for q in range(1, N) if (mask >> (q - 1)) & 1)
        A_comp = tuple(q for q in range(N) if q not in A)
        small, large = (A, A_comp) if len(A) <= len(A_comp) else (A_comp, A)
        psi_mat = psi_tensor.transpose(small + large).reshape(2 ** len(small), -1)
        rho = np.dot(psi_mat, psi_mat.conj().T)          # reduced density matrix of the smaller side
        mixedness_sum += 1.0 - np.vdot(rho, rho).real    # 1 - Tr[rho^2]

    return max(2.0 ** (3 - N) * mixedness_sum, 0.0)


# --- Meyer-Wallach measure ---

def compute_meyer_wallach(psi_data, N):
    """Q_MW = (2/N) * sum_k (1 - Tr[rho_k^2]), rho_k = reduced state of qubit k."""
    psi_tensor = jnp.array(psi_data).reshape((2,) * N)
    total = 0.0
    for k in range(N):
        psi_k  = jnp.moveaxis(psi_tensor, k, 0).reshape(2, -1)
        rho_k  = psi_k @ psi_k.conj().T
        total += 1.0 - float(jnp.real(jnp.trace(rho_k @ rho_k)))
    return (2.0 / N) * total


# --- Data generation ---

if __name__ == "__main__":
    for tag in ("haar", "sep"):
        for N in N_LIST:
            f_states = os.path.join(DATA_DIR, f"{tag}_states_N={N}_Nstates={N_STATES}.npy")
            f_exact  = os.path.join(DATA_DIR, f"exact_{tag}_N={N}_Nstates={N_STATES}.npy")
            if os.path.exists(f_exact):
                print(f"{tag} N={N}: {f_exact} exists, skipped")
                continue

            states = np.load(f_states)

            t0 = time.time()
            results = np.empty((N_STATES, 8))
            for i in range(N_STATES):
                srm_density, i_rm, q_cond, bound_1, bound_2 = exact_values(states[i], N)
                if tag == "sep":
                    c_n_sq, q_mw, s_ee = 0.0, 0.0, 0.0      # exact for product states
                else:
                    c_n_sq = compute_exact_concurrence_sq(states[i], N)
                    q_mw   = compute_meyer_wallach(states[i], N)
                    s_ee   = compute_entanglement_entropy(states[i], N)
                results[i] = srm_density, c_n_sq, q_mw, i_rm, s_ee, q_cond, bound_1, bound_2
            np.save(f_exact, results)
            print(f"{tag} N={N}: {N_STATES} states in {time.time() - t0:.0f} s, saved {f_exact}")
