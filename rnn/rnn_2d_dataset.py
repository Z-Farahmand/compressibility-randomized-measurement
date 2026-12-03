import os

import numpy as np


# ----------------------------------------------------------------------------------
# Site order
#
# The sample files list the sites in MPS order, and the MPS runs through the lattice
# as a snake (snake_index in dmrg_tfim_2d.jl): row 1 from x=1 to x=Lx, row 2 from x=Lx
# back to x=1, row 3 from x=1 to x=Lx, ...  With file positions for a 8x8 lattice:
#
#     y=1:    0   1   2   3   4   5   6   7
#     y=2:   15  14  13  12  11  10   9   8
#     y=3:   16  17  18  19  20  21  22  23
#
# x is the periodic direction, y the open one.
#
# The RNN (rnn_2d_models.py) works on a grid samples[:, nx, ny] and passes information
# between grid neighbours (nx -/+ 1, ny) and (nx, ny - 1). For those to be physical
# nearest neighbours, every row of the grid has to run in the same direction.
#
# Convention used everywhere in the 2D RNN codes:
#   the RNN always receives the LATTICE GRID  grid[:, row, col]  with
#   row = y - 1 (open direction) and col = x - 1 (periodic direction).
#   The conversion from file order happens here, in snake_to_grid(), and nowhere else.
#   Weights trained this way must always be fed through snake_to_grid().
# ----------------------------------------------------------------------------------

def snake_to_grid(samples, n_rows, n_cols):
    """File order (MPS snake) -> lattice grid.

    samples : (n_samples, n_rows * n_cols), one sample per line as stored in the file
    returns : (n_samples, n_rows, n_cols) with grid[:, y - 1, x - 1] = site (x, y)
    """
    grid = np.array(samples).reshape(-1, n_rows, n_cols)      # np.array -> a copy, the input is not modified
    grid[:, 1::2, :] = grid[:, 1::2, ::-1].copy()             # rows y = 2, 4, 6, ... are stored right to left
    return grid


def grid_to_snake(grid):
    """Inverse of snake_to_grid: lattice grid -> file order (MPS snake)."""
    out = np.array(grid)
    out[:, 1::2, :] = out[:, 1::2, ::-1].copy()
    return out.reshape(out.shape[0], -1)


def create_dataset(path, Nx, Ny, batch_size, train_size, val_size, seed, split_path=None):
    """Load one sample file and cut it ONCE into disjoint train / validation / test sets.

    Nx, Ny are the grid sizes in the RNN's naming: samples[:, nx, ny]. With the
    convention above, Nx is the number of rows (open direction, physical Ly) and Ny
    the number of columns (periodic direction, physical Lx).

    A single seeded permutation of the line indices is cut into three parts:
        train : first `train_size` lines of the permutation
        val   : next `val_size` lines
        test  : everything else (never used for training or early stopping)
    The indices (line numbers in the sample file, 0-based) are saved to `split_path`.

    Returns (all in the lattice-grid site order, see snake_to_grid)
        train : (n_train_batches, batch_size, Nx, Ny) float32
        val   : (val_size, Nx, Ny) float32
        test  : (n_test, Nx, Ny) float32
        idx   : dict with the three index arrays
    """
    data = np.loadtxt(path, dtype=np.float32)
    n_samples = data.shape[0]
    assert data.shape[1] == Nx * Ny, data.shape
    assert train_size + val_size < n_samples

    # file order (MPS snake) -> lattice grid; the only place where the site order is changed
    data = snake_to_grid(data, n_rows=Nx, n_cols=Ny)

    perm = np.random.default_rng(seed).permutation(n_samples)

    # Training needs full batches, and exactly `train_size` samples must be used:
    # the training set has to be a whole number of batches (30000 = 125 x 240; 100 = 1 x 100).
    # Validation is only evaluated, so all `val_size` lines are used.
    n_train = (train_size // batch_size) * batch_size
    assert n_train == train_size and n_train > 0, (
        f"train_size={train_size} is not a whole number of batches of {batch_size}")
    idx = {
        "train": perm[:n_train],
        "val": perm[train_size:train_size + val_size],
        "test": perm[train_size + val_size:],
    }

    # the three sets must not share a single line of the file
    assert np.intersect1d(idx["train"], idx["val"]).size == 0
    assert np.intersect1d(idx["train"], idx["test"]).size == 0
    assert np.intersect1d(idx["val"], idx["test"]).size == 0

    if split_path is not None:
        os.makedirs(os.path.dirname(split_path), exist_ok=True)
        np.savez(split_path, source=os.path.basename(path), seed=np.asarray(seed), **idx)

    train = data[idx["train"]].reshape(n_train // batch_size, batch_size, Nx, Ny)
    val = data[idx["val"]]
    test = data[idx["test"]]

    return train, val, test, idx
