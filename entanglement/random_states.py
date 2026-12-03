"""
Haar-random and random product states of N = 2, 4, 6, 8 qubits, 1000 states each.

    python random_states.py

Files written to <repo>/data/random_states/, with tag = haar or sep (product):

    {tag}_states_N={N}_Nstates=1000.npy   (1000, 2^N)  state vectors

The states are drawn without a seed. Existing files are never overwritten.
"""

import os

import numpy as np
from qiskit.quantum_info import random_statevector

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'random_states'))

N_LIST   = [2, 4, 6, 8]
N_STATES = 1000


def random_haar_state(n):
    """Haar-random n-qubit state, shape (2^n,)."""
    return random_statevector(2 ** n).data


def random_separable_state(n):
    """Haar-random product state |psi_1> x ... x |psi_n>, shape (2^n,)."""
    psi = random_statevector(2).data
    for _ in range(1, n):
        psi = np.kron(psi, random_statevector(2).data)
    return psi


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    for tag, draw_state in (("haar", random_haar_state), ("sep", random_separable_state)):
        for N in N_LIST:
            f_states = os.path.join(DATA_DIR, f"{tag}_states_N={N}_Nstates={N_STATES}.npy")
            if os.path.exists(f_states):
                print(f"{tag} N={N}: {f_states} exists, skipped")
                continue

            states = np.empty((N_STATES, 2 ** N), dtype=np.complex128)
            for i in range(N_STATES):
                states[i] = np.asarray(draw_state(N))
            np.save(f_states, states)
            print(f"{tag} N={N}: {N_STATES} states saved in {f_states}")
