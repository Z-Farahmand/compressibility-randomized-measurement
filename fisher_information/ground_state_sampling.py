import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from functools import partial

# ============================================================
# 1. TFIM sparse Hamiltonian pieces on CPU (SciPy CSR)
#    H(g) = -J \sum ZZ - g * \sum X
# ============================================================
def tfim_sparse_parts_csr(N, J=1.0):
    dim = 1 << N
    idx = np.arange(dim, dtype=np.int64)

    # Diagonal ZZ part
    diag = np.zeros(dim, dtype=np.float64)
    for i in range(N):
        j = (i + 1) % N
        bi = (idx >> i) & 1
        bj = (idx >> j) & 1
        parity = 1 - 2.0 * (bi ^ bj)
        diag -= J * parity

    Hzz = sp.diags(diag, offsets=0, format="csr")

    # Off-diagonal X part
    rows = np.tile(idx, N)
    cols = np.concatenate([idx ^ (1 << i) for i in range(N)])
    data = np.ones(dim * N, dtype=np.float64)
    Hx = sp.csr_matrix((data, (rows, cols)), shape=(dim, dim))

    return Hzz, Hx


def get_exact_ground_state(Hzz, Hx, g, v0=None, tol=1e-10, maxiter=None):
    """
    Ground state from sparse Lanczos/ARPACK:
        H(g) = Hzz - g * Hx

    v0: optional warm start.
    """
    H = Hzz - g * Hx
    evals, evecs = sla.eigsh(H, k=1, which="SA", v0=v0, tol=tol, maxiter=maxiter)
    psi = evecs[:, 0]
    return evals[0], psi


def align_phase(target, source):
    """
    Remove arbitrary global phase/sign of 'source' to match 'target'.
    """
    overlap = np.vdot(target, source)
    if np.abs(overlap) < 1e-15:
        return source
    phase = overlap / np.abs(overlap)
    return source / phase


# ============================================================
# 2. POVM definitions
# ============================================================
def get_povm_mats(povm_type="pauli6"):
    if povm_type == "Tetra":
        I = jnp.eye(2, dtype=jnp.complex128)
        X = jnp.array([[0, 1], [1, 0]], dtype=jnp.complex128)
        Y = jnp.array([[0, -1j], [1j, 0]], dtype=jnp.complex128)
        Z = jnp.array([[1, 0], [0, -1]], dtype=jnp.complex128)

        vecs = jnp.array([
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
        ], dtype=jnp.float64) / jnp.sqrt(3.0)

        mats = [0.25 * (I + v[0] * X + v[1] * Y + v[2] * Z) for v in vecs]
        return jnp.stack(mats)

    elif povm_type == "pauli6":
        def pXp(theta, phi):
            c = jnp.cos(theta / 2.0)
            s = jnp.sin(theta / 2.0)
            phase_n = jnp.exp(-1j * phi)
            phase_p = jnp.exp(1j * phi)
            return jnp.array(
                [[c**2, c * s * phase_n],
                 [c * s * phase_p, s**2]],
                dtype=jnp.complex128
            )

        def mXm(theta, phi):
            c = jnp.cos(theta / 2.0)
            s = jnp.sin(theta / 2.0)
            phase_n = jnp.exp(-1j * phi)
            phase_p = jnp.exp(1j * phi)
            return jnp.array(
                [[s**2, -c * s * phase_n],
                 [-c * s * phase_p, c**2]],
                dtype=jnp.complex128
            )

        Ps = 1.0 / 3.0
        pi = jnp.pi
        mats = [
            Ps * pXp(pi / 2, 0.0),         # +X
            Ps * mXm(pi / 2, 0.0),         # -X
            Ps * pXp(pi / 2, pi / 2),      # +Y
            Ps * mXm(pi / 2, pi / 2),      # -Y
            Ps * pXp(0.0, 0.0),            # +Z
            Ps * mXm(0.0, 0.0),            # -Z
        ]
        return jnp.stack(mats)

    else:
        raise ValueError(f"Unknown POVM type: {povm_type}")


# ============================================================
# 3. Log-probability of POVM outcome strings
# ============================================================
@partial(jax.jit, static_argnames=("N",))
def get_log_prob_batch(psi, outcomes, povm_mats, N):
    """
    psi: shape (2**N,)
    outcomes: shape (batch, N), entries in {0,...,n_outcomes-1}
    povm_mats: shape (n_outcomes, 2, 2)
    Returns log p(x) for each outcome string x.
    """
    psi_tensor = psi.reshape((2,) * N)

    def single_prob(outcome_row):
        curr = psi_tensor
        for i in range(N):
            op = povm_mats[outcome_row[i]]
            curr = jnp.tensordot(op, curr, axes=[[1], [i]])
            curr = jnp.moveaxis(curr, 0, i)
        p = jnp.real(jnp.vdot(psi_tensor, curr))
        return p

    probs = jax.vmap(single_prob)(outcomes)
    probs = jnp.maximum(probs, 1e-16)
    return jnp.log(probs)


# ============================================================
# 4. GPU Metropolis sampler with warm-startable chains
# ============================================================
@partial(jax.jit, static_argnames=("N", "n_steps"))
def sample_metropolis_gpu(
    psi,
    povm_mats,
    init_states,
    key,
    N,
    n_steps=50,
):
    """
    Vectorized Metropolis-Hastings sampler.

    psi         : shape (2**N,)
    povm_mats   : shape (n_outcomes, 2, 2)
    init_states : shape (n_chains, N)
    key         : PRNGKey
    N           : system size
    n_steps     : MH steps per chain

    Returns:
        final_states: shape (n_chains, N)
        key_out
    """
    n_chains = init_states.shape[0]
    n_outcomes = povm_mats.shape[0]

    current_states = init_states
    current_log_probs = get_log_prob_batch(psi, current_states, povm_mats, N)

    def update_step(carry, _):
        states, log_probs, k = carry
        k, k_site, k_val, k_acc = jax.random.split(k, 4)

        sites = jax.random.randint(k_site, (n_chains,), 0, N)
        new_vals = jax.random.randint(k_val, (n_chains,), 0, n_outcomes)

        batch = jnp.arange(n_chains)
        proposals = states.at[batch, sites].set(new_vals)

        proposal_log_probs = get_log_prob_batch(psi, proposals, povm_mats, N)
        log_ratios = proposal_log_probs - log_probs
        log_u = jnp.log(jax.random.uniform(k_acc, (n_chains,), minval=1e-16, maxval=1.0))

        accept = log_u < log_ratios
        states = jnp.where(accept[:, None], proposals, states)
        log_probs = jnp.where(accept, proposal_log_probs, log_probs)

        return (states, log_probs, k), None

    (final_states, _, key_out), _ = jax.lax.scan(
        update_step,
        (current_states, current_log_probs, key),
        xs=None,
        length=n_steps,
    )

    return final_states, key_out


def init_random_chains(n_chains, N, n_outcomes, seed=42):
    key = jax.random.PRNGKey(seed)
    states = jax.random.randint(key, (n_chains, N), 0, n_outcomes)
    return states, key
