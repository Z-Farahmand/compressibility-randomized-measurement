# RNN codes

A run is one independent training of the RNN for one field, with a new random choice of the training and test shots and a new random initialization. The results in the paper are averaged over nine runs.

**1D** (`rnn_1d_tfim.py`, `rnn_1d_xxz.py`): the codes take no arguments. The system size `N`, the number of training shots `Ns` and the number of runs `no_runs` are set at the top of the main block. The fields are set at the same place, as the array `param_TFIM` ($h$, 80 values from 0.6 to 2.0) or `param_XXZ` ($\Delta$, 99 values from -2.0 to 3.0), and one call goes through all of them.

**2D** (`rnn_2d_train.py`, `rnn_2d_compress.py`): the lattice is fixed to 8x8 (`NX`, `NY` and `DATA_DIR` at the top of both codes). The number of training shots is the environment variable `RNN_TRAIN_SIZE` (default 30000). The number of runs is `N_RUNS` in `rnn_2d_train.py`; a second argument selects some of them, for example `python rnn/rnn_2d_train.py <h_index> 1,2,3`.

`arithmetic_coding.py` is modified from DeepMind's `language_modeling_is_compression` and is under the Apache 2.0 license (`LICENSE-APACHE`).
