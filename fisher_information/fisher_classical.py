import os
import argparse

import jax.numpy as jnp
import numpy as np

from ground_state_sampling import (
    tfim_sparse_parts_csr,
    get_exact_ground_state,
    align_phase,
    get_povm_mats,
    get_log_prob_batch,
    sample_metropolis_gpu,
    init_random_chains,
)

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'fisher_information'))

# ============================================================
# 1. Fisher estimator at fixed g
# ============================================================
def fisher_finite_diff_exact(
    g,
    N,
    Hzz,
    Hx,
    povm_mats,
    chain_states,
    sampler_key,
    psi_guess=None,
    eps=1e-4,
    eig_tol=1e-13,
    init_sampler_steps=300,
    refresh_sampler_steps=100,
    first_g=False,
):
    """
    Estimate the classical Fisher information at field g:
        F_C(g) = E_{x ~ p_g}[(d/dg log p_g(x))^2]

    Uses exact ground states at g, g+eps, g-eps and Metropolis samples
    from p_g(x).
    """
    # ----- Ground state at g with warm start -----
    eval0, psi0 = get_exact_ground_state(Hzz, Hx, g, v0=psi_guess, tol=eig_tol)

    # ----- Ground states at g +/- eps, warm-started from psi0 -----
    _, psip = get_exact_ground_state(Hzz, Hx, g + eps, v0=psi0, tol=eig_tol)
    _, psim = get_exact_ground_state(Hzz, Hx, g - eps, v0=psi0, tol=eig_tol)

    # ----- Align phases to psi0 -----
    psip = align_phase(psi0, psip)
    psim = align_phase(psi0, psim)

    # Convert to JAX arrays once
    psi0_j = jnp.array(psi0, dtype=jnp.complex128)
    psip_j = jnp.array(psip, dtype=jnp.complex128)
    psim_j = jnp.array(psim, dtype=jnp.complex128)

    # ----- Sampling from p_g -----
    n_steps = init_sampler_steps if first_g else refresh_sampler_steps
    chain_states, sampler_key = sample_metropolis_gpu(
        psi0_j,
        povm_mats,
        chain_states,
        sampler_key,
        N=N,
        n_steps=n_steps,
    )

    # ----- Score estimator -----
    log_p_plus = get_log_prob_batch(psip_j, chain_states, povm_mats, N)
    log_p_minus = get_log_prob_batch(psim_j, chain_states, povm_mats, N)
    scores = (log_p_plus - log_p_minus) / (2.0 * eps)
    fisher = jnp.mean(scores**2)

    return float(fisher), psi0, chain_states, sampler_key, eval0


# ============================================================
# 2. Main scan
# ============================================================
def run_scan(
    N_list=(5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17),
    povm_choice="pauli6",
    n_chains=10000,
    g_vals=np.linspace(0.6, 2.0, 80),
    eps=1e-4,
    eig_tol=1e-13,
    init_sampler_steps=300,
    refresh_sampler_steps=100,
    J=1.0,
    seed=80,
    save=True,
):
    povm_mats = get_povm_mats(povm_choice)
    n_outcomes = int(povm_mats.shape[0])

    for N in N_list:
        print(f"\n=== Optimized Exact Scan N={N} ===")
        print("Building sparse Hamiltonian parts once...")
        Hzz, Hx = tfim_sparse_parts_csr(N, J=J)

        fisher_vals = []
        energies = []

        # Warm start for eigensolver along the g scan
        psi_prev = None

        # Warm start for Metropolis chains along the g scan
        chain_states, sampler_key = init_random_chains(n_chains, N, n_outcomes, seed=seed)

        for ig, g in enumerate(g_vals):
            print(f"  Solving/sampling at g = {g:.2f} ...")

            F, psi_prev, chain_states, sampler_key, E0 = fisher_finite_diff_exact(
                g=g,
                N=N,
                Hzz=Hzz,
                Hx=Hx,
                povm_mats=povm_mats,
                chain_states=chain_states,
                sampler_key=sampler_key,
                psi_guess=psi_prev,
                eps=eps,
                eig_tol=eig_tol,
                init_sampler_steps=init_sampler_steps,
                refresh_sampler_steps=refresh_sampler_steps,
                first_g=(ig == 0),
            )

            fisher_vals.append(F)
            energies.append(E0)
            print(f"    -> E0 = {E0:.12f} | CFI = {F:.8f}")

        fisher_vals = np.array(fisher_vals, dtype=np.float64)
        energies = np.array(energies, dtype=np.float64)

        if save:
            os.makedirs(DATA_DIR, exist_ok=True)
            np.save(
                os.path.join(DATA_DIR, f"Fisher_vs_h_N={N}_nchains={n_chains}.npy"),
                np.array([fisher_vals, g_vals], dtype=object)
            )
            np.save(
                os.path.join(DATA_DIR, f"Ground_energy_vs_h_N={N}.npy"),
                np.array([energies, g_vals], dtype=object)
            )

        print(f"Finished N={N}")


# ============================================================
# 3. Entry point
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N_list", type=int, nargs="+",
                        default=[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
    parser.add_argument("--n_chains", type=int, default=10000)
    args = parser.parse_args()

    run_scan(
        N_list=args.N_list,
        povm_choice="pauli6",
        n_chains=args.n_chains,
        g_vals=np.linspace(0.6, 2.0, 80),
        eps=1e-4,
        eig_tol=1e-13,
        init_sampler_steps=300,
        refresh_sampler_steps=100,
        J=1.0,
        seed=80,
        save=True,
    )
