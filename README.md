# Compressibility of randomized quantum measurement records

This repository contains all the codes for reproducing the results of the paper *"Compressibility of randomized quantum measurement records reveals entanglement and criticality"*.

## Structure

| Folder | Content |
|---|---|
| `hamiltonians_data/` | DMRG codes and the randomized Pauli measurement sampler |
| `zip_compression/` | compression of the measurement shots with general-purpose compressors |
| `rnn/` | RNN training, and compression with the RNN and arithmetic coding |
| `transformer/` | one transformer for all fields and sizes of the 1D TFIM: randomized measurement entropy (RME) and Fisher information |
| `entanglement/` | lower bounds of the RME and entanglement measures (1D TFIM, Haar-random and random product states) |
| `fisher_information/` | classical and quantum Fisher information of the 1D TFIM from exact diagonalization |
| `mutual_information/` | mutual information of randomized measurement outcomes (1D TFIM and XXZ models) |
| `data/` | output of the codes; includes the trained transformer and its results |

## Requirements

- Julia with `ITensors`, `ITensorMPS` and `NPZ` for the DMRG codes.
- Python 3 with `numpy`, `scipy` and `matplotlib`, plus:
  - `torch` and a CUDA GPU for the MPS samplers,
  - `tensorflow` for the 1D RNN codes,
  - `jax`, `flax`, `optax` and `orbax-checkpoint` for the 2D RNN codes,
  - `jax` for the transformer, the Fisher information and the exact entanglement measures,
  - `qiskit` for the random states.

## How to run

The commands are given from the repository root, and the commands of each part are run in order. The first part provides the ground states and measurement shots used by the ZIP, RNN and lower-bound codes.

### Ground states and measurement shots

Models: `TFIM_1D`, `XXZ_1D`, `TFIM_2D`. Output in `data/<model>/L=<size>/`: `tensors/`, `samples/` (one shot per row; digits 0, 1 = ±x, 2, 3 = ±y, 4, 5 = ±z) and `logP/` (natural logarithm of the probability of each shot).

```bash
julia hamiltonians_data/dmrg_tfim_1d.jl <h_index> <L>              # h_index = 1 ... 80
julia hamiltonians_data/dmrg_xxz_1d.jl <delta_index> <L>           # delta_index = 1 ... 99
julia -p <workers> hamiltonians_data/dmrg_tfim_2d.jl <Lx> <Ly>     # all 60 fields
python hamiltonians_data/sample_mps.py --model TFIM_1D --size 40 --index 0       # index = 0 ... 79
python hamiltonians_data/sample_mps.py --model TFIM_2D --size 12x12 --index 0    # index = 0 ... 59
```

The sampler uses all visible GPUs (limit them with `CUDA_VISIBLE_DEVICES`) and draws `batch_size * num_chunks` shots on each (`--batch_size`, default 10000; `--num_chunks`, default 5).

### ZIP compression

`--compression`: 0 = LZ77-Zlib, 1 = GZIP, 2 = BZIP2, 3 = LZMA. `--index` is the one of the sampler.

Output in `data/<model>/L=<size>/compressed_files/<compressor>/`: the normalized compressed size of each shot, whose mean is the proxy for the RME per spin.

```bash
python zip_compression/zip_compression.py --model TFIM_1D --size 40 --index 0 --compression 3
python zip_compression/zip_compression.py --model TFIM_2D --size 12x12 --index 0 --compression 2 --normalization mean
```

### RNN and arithmetic coding

Output in `data/<model>/L=<size>/rnn/Nt=<training shots>/`: the trained RNNs, their cross-entropy on test shots, and the compressed lengths of shots with the RNN and arithmetic coding.

```bash
python rnn/rnn_1d_tfim.py                                          # 1D TFIM, L = 60
python rnn/rnn_1d_xxz.py                                           # 1D XXZ, L = 40
python rnn/rnn_2d_train.py <h_index>                               # 2D TFIM, 8x8; h_index = 0 ... 59
python rnn/rnn_2d_compress.py <h_index> <training shots> <run>     # run = 1 ... 9
```

### Transformer

Output in `data/transformer/`: the data sets (`samples/`), the trained transformer (`run/`), and `fisher_multi_n.csv`, the RME and Fisher information of every system size and field from the transformer and from exact diagonalization. The transformer and the table of the paper are included; the last two commands overwrite them.

```bash
for n in 4 6 8 10 12 14 16; do python transformer/generate_data.py --n $n --seed $((1234 + n)); done
python transformer/train.py
python transformer/estimate.py --exact
```

### Lower bounds of the RME and entanglement measures

Output of the first command in `data/TFIM_1D/L=<size>/lower_bound/`: the shots and a summary with the RME and its two lower bounds for every field. Output of the other two in `data/random_states/`: the random states and their exact RME, lower bounds and entanglement measures.

```bash
python entanglement/sample_mps_lower_bound.py --size 12            # 1D TFIM
python entanglement/random_states.py
python entanglement/exact_measures.py
```

### Fisher information

Output in `data/fisher_information/`: the classical Fisher information of the randomized Pauli measurement and the quantum Fisher information, for every system size and field. The last command prints the slope of the fit of the classical against the quantum Fisher information.

```bash
python fisher_information/fisher_classical.py
python fisher_information/fisher_quantum.py
python fisher_information/fit_fisher.py
```

### Mutual information

Output in `data/mutual_information/<model>/`, with `<model>` = `TFIM` or `XXZ`: the ground states and shots of every system size in `L=<L>/`, and in `MI/` the mutual information between the measurement outcomes of the two parts of the chain, for every cut.

```bash
julia mutual_information/dmrg_tfim_pbc.jl
julia mutual_information/dmrg_xxz_pbc.jl
python mutual_information/sample_blocks_tfim.py
python mutual_information/sample_blocks_xxz.py
python mutual_information/compute_MI.py
```
