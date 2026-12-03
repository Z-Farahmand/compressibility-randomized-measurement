# Lower bounds of the RME and entanglement measures

All quantities are in nats.

- `sample_mps_lower_bound.py`: one system size per call (`--size`), for the 80 fields $h$ from 0.6 to 2.0. It needs the ground states written by `hamiltonians_data/dmrg_tfim_1d.jl` for that size. It uses all visible GPUs (limit them with `CUDA_VISIBLE_DEVICES`) and draws `batch_size * num_chunks` shots on each (`--batch_size`, default 1050; `--num_chunks`, default 120). The summary `summary_TFIM_size=<L>.txt` has one row per field, and its header names the columns.
- `random_states.py`: the numbers of qubits `N_LIST` (2, 4, 6, 8) and the number of states `N_STATES` (1000) are set at the top of the code. The states are drawn without a seed, and existing files are not overwritten.
- `exact_measures.py`: `N_LIST` and `N_STATES` at the top of the code must be the same as in `random_states.py`. Each output file `exact_<haar or sep>_N=<N>_Nstates=1000.npy` has one row per state and 8 columns: RME per spin, squared multipartite concurrence, Meyer-Wallach measure, mutual information of the outcomes of the two halves, entanglement entropy of the two halves, Q_cond, first lower bound per spin, second lower bound per spin.
