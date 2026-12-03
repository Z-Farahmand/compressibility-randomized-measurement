# Transformer codes

One transformer is trained on the measurement shots of all system sizes and fields of the 1D TFIM with open boundaries. The field $g$ is called `gamma` in the codes.

All settings are command-line options, and their default values are the ones used for the paper (`--help` lists them):

- `generate_data.py`: one system size per call (`--n`). The fields are set with `--gamma-start`, `--gamma-stop` and `--gamma-step` (0.50 to 1.50 in steps of 0.05), and the number of shots per field with `--shots` (500000).
- `train.py`: the system sizes are those of the data sets given with `--data` (default: 4, 6, ..., 16). The fields in `--holdout-gammas` (0.75, 0.85, ..., 1.25) are not used for training; they select the best epoch.
- `estimate.py`: the system sizes are set with `--ns`, the fields with `--gammas` and the number of shots per field with `--shots` (100000). With `--exact`, the results from exact diagonalization are added.

GPUs: `train.py` uses all visible GPUs. `--num-devices` limits it to the first few, and `CUDA_VISIBLE_DEVICES` selects which ones are visible; the batch size (`--batch-size`, default 12288 shots) must be a multiple of the number of GPUs. `estimate.py` uses one GPU for the transformer, or the CPU if there is none. `generate_data.py` runs on the CPU.

The entropies in `fisher_multi_n.csv` are in nats.
