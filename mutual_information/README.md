# Mutual information codes

Mutual information between the measurement outcomes of the two parts of a periodic chain, for the ground states of the 1D TFIM at $h = 1$ and of the 1D XXZ model at $\Delta = -0.5$. All quantities are in nats. Everything is written to `data/mutual_information/<model>/`, with `<model>` = `TFIM` or `XXZ`.

The codes take no arguments, and one call goes through all system sizes.

- `dmrg_tfim_pbc.jl`, `dmrg_xxz_pbc.jl`: the system sizes `L_list` (TFIM: 50, 60, ..., 150; XXZ: 30, 40, ..., 80) and the parameter (`h` or `current_delta`) are set in the main block. Output: `L=<L>/tensors/`.
- `sample_blocks_tfim.py`, `sample_blocks_xxz.py`: `L_list` and the parameter are set in the main block and must be the same as in the DMRG code. The code uses all visible GPUs (limit them with `CUDA_VISIBLE_DEVICES`) and draws `batch size * number of chunks` shots on each; the two numbers are set for each system size in `batch_confg` (1000 and 25; the paper uses 4 GPUs, which gives 100000 shots). A size that already has shots is skipped. Output in `L=<L>/`, with one row per shot:
  - `data/`: the shots;
  - `logP/`: the logarithm of the probability of the shot;
  - `logP_L/`: column i is the logarithm of the probability of the outcomes of the spins 0, ..., i;
  - `logP_R/`: column i is the logarithm of the probability of the outcomes of the spins i, ..., L-1.
- `compute_MI.py`: the system sizes and the parameters are set in `MODELS` at the top of the code. Output: `MI/MI_<parameter>=<value>_<model>_size=<L>.txt`, with one row per cut (the first 1, 2, ..., L-1 spins against the rest) and two columns: the mutual information and its error.
