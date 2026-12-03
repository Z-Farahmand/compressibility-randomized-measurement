# Fisher information codes

1D TFIM with periodic boundaries, at the 80 fields $g$ from 0.6 to 2.0. The Fisher information is saved for the whole chain, not per spin.

- `fisher_classical.py`: the system sizes are set with `--N_list` (default 5, ..., 17) and the number of shots per field with `--n_chains` (default 10000); each shot is the last string of one Metropolis chain. The fields `g_vals`, the finite-difference step `eps` and the seed are set in the call of `run_scan` at the end of the code. It runs on a GPU if JAX sees one, and on the CPU otherwise. Output for each size, to be loaded with `np.load(..., allow_pickle=True)`:
  - `Fisher_vs_h_N=<N>_nchains=<chains>.npy`: row 0 is the Fisher information, row 1 the fields;
  - `Ground_energy_vs_h_N=<N>.npy`: row 0 is the ground-state energy, row 1 the fields.
- `fisher_quantum.py`: the system sizes `L_size`, the fields `h_values` and the finite-difference step `dh` are set in the main block. Output: `Quantum_Fisher_vs_h.npz` with `L_size`, `h_values` and `cfi_matrix` (one row per size).
- `fit_fisher.py`: needs the outputs of the two codes above for the same sizes, with 10000 chains. It prints the slope and writes no file.
- `ground_state_sampling.py`: the functions used by `fisher_classical.py`.
