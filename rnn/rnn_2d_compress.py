"""Lossless compression of the measurement samples with a trained 2D RNN and an arithmetic coder.

Every test sample of one field is coded on its own: one code word per sample. The number of
digits of the code word times log2(base) is the size of the compressed sample in bits; divided
by the 64 sites it is the "RNN + AC" estimate of the entropy per site.

  1. Coding order. An arithmetic coder must receive the symbols in the order in which the model
     generates them: symbol t is coded with the conditional q(s_t | s_1 ... s_{t-1}), and the
     decoder can only recompute that conditional from the symbols it has already decoded.
     GRNN_2D (rnn_2d_models.py) generates the sites along its own path: ny = 0 with
     nx = 0 ... 7, then ny = 1 with nx = 7 ... 0, and so on. rnn_site_order() returns that path
     and the coder follows it.
  2. Site order of the input. A file line goes through rnn_2d_dataset.snake_to_grid() before
     the RNN, exactly as in training.
  3. Samples. The saved test lines of the run are coded (Splits/split_h=<h>_key=<key>.npz,
     entry "test"). They were never used for training or for stopping.
  4. Probability floor, coding_pdf(). The coder cannot represent a probability of zero, and
     the float32 softmax of the RNN can return exactly zero. Every conditional is therefore
     renormalised and mixed with a uniform floor, in the same way for coding and decoding.
     For ordinary samples this changes the cross-entropy by about 1e-6 bits per site.
  5. The conditionals of all samples come from compiled, batched calls of
     GRNN_2D.probability_dist; only the coder itself runs sample by sample.
  6. Self-check. Every job decodes the first N_DECODE code words again, recomputing each
     conditional from the decoded sites only, and stops with an error unless the original
     file lines come back exactly.

usage:  python rnn_2d_compress.py <field index> <N_t> <run index>
        field index : position in the list of sample files sorted by h (0 = smallest h)
        N_t         : training-set size of the run whose weights are used
        run index n : the run with jax.random.key(111 * n)

Reads samples/ and rnn/Nt=<N_t>/run_<n>/ (with Model/, Splits/, Results/ written by
rnn_2d_train.py) in <repo>/data/TFIM_2D/L=8x8/. Output:
        <repo>/data/TFIM_2D/L=8x8/rnn/Nt=<N_t>/run_<n>/Arithmetic/ac_h=<h>_key=<key>.npz
A field whose output file already exists is skipped.
"""
import os
import sys
import time

import numpy as np

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

from rnn_2d_models import GRNN_2D
from rnn_2d_cells import GRU_2D_tens
from rnn_2d_dataset import snake_to_grid, grid_to_snake
from arithmetic_coding import Encoder, Decoder

# All inputs and outputs live in <repo>/data/TFIM_2D/L=8x8/
DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'TFIM_2D', 'L=8x8'))

NH = 64            # hidden units
K = 6              # outcomes per site
NX = NY = 8
SYS_SIZE = NX * NY

# (base, precision) of the coder. The first pair gives the main result; the second one
# (binary output) is saved too.
CODERS = ((6, 30), (2, 32))
EPS = float(np.finfo(np.float32).eps)   # probability floor per outcome, 1.19e-7
CHUNK = 1000       # samples per compiled call
N_DECODE = 100     # code words decoded again in every job


def rnn_site_order(Nx, Ny):
    """Sites (nx, ny) in the order in which GRNN_2D generates them.

    Same loops as GRNN_2D.__call__ / probability_dist in rnn_2d_models.py: the outer loop runs over
    ny, the inner one over nx, forwards for even ny and backwards for odd ny. The conditional
    of a site depends only on the sites that come before it in this list.
    """
    order = []
    for ny in range(Ny):
        nxs = range(Nx) if ny % 2 == 0 else range(Nx - 1, -1, -1)
        order.extend((nx, ny) for nx in nxs)
    return order


def coding_pdf(probs):
    """Distribution handed to the coder: renormalised and mixed with a uniform floor.

    probs : (..., K) conditional probabilities from the RNN (float64)
    Every outcome gets at least EPS, and the result sums to exactly 1. That matters: the coder
    gives whatever is missing from 1 to the last outcome, so a floor that does not sum to 1
    would code the last outcome with a different probability than the one returned here.
    """
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return (1.0 - probs.shape[-1] * EPS) * probs + EPS


def encode_sample(symbols, pdfs, order, base, precision):
    """Code one sample. symbols : (Nx, Ny) integers, pdfs : (Nx, Ny, K) from coding_pdf().
    Returns the code word as a list of digits in {0, ..., base - 1}."""
    code = []
    encoder = Encoder(base=base, precision=precision, output_fn=code.append)
    for nx, ny in order:
        encoder.encode(pdfs[nx, ny], int(symbols[nx, ny]))
    encoder.terminate()
    return code


def decode_samples(conditionals, codes, order, base, precision, Nx, Ny):
    """Inverse of encode_sample() for a batch of code words.

    conditionals(grid) must return the coding pdfs (n, Nx, Ny, K) for a batch of grids. At
    every step it is called with the sites decoded so far (all other sites are zero), and
    only the pdf of the site that is decoded next is read.
    Returns the decoded grids (n, Nx, Ny).
    """
    def reader(code):
        digits = iter(code)
        return lambda: next(digits, None)

    decoders = [Decoder(base=base, precision=precision, input_fn=reader(code)) for code in codes]
    grid = np.zeros((len(codes), Nx, Ny), np.float32)
    for nx, ny in order:
        pdfs = conditionals(grid)[:, nx, ny]
        for m, decoder in enumerate(decoders):
            grid[m, nx, ny] = decoder.decode(pdfs[m])
    return grid


def field_of(filename):
    for part in filename.split('_'):
        if part.startswith('h='):
            return part.split('=')[1]
    return None


def in_chunks(fn, params, x):
    """fn(params, x) in chunks of CHUNK samples. Every chunk is padded with zeros to the same
    shape, so that one compiled function is used for everything, also for the decoding check."""
    out = []
    for i in range(0, len(x), CHUNK):
        chunk = x[i:i + CHUNK]
        n = len(chunk)
        if n < CHUNK:
            chunk = np.concatenate([chunk, np.zeros((CHUNK - n,) + chunk.shape[1:], chunk.dtype)])
        out.append(np.asarray(fn(params, jnp.asarray(chunk)))[:n])
    return np.concatenate(out)


if __name__ == "__main__":

    h_ind, n_t, run_id = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    seed = 111 * run_id

    # same file list and order as rnn_2d_train.py
    samples_dir = os.path.join(DATA_DIR, "samples")
    files = sorted((f for f in os.listdir(samples_dir) if f.startswith("samples_h=")),
                   key=lambda f: float(field_of(f)))
    filename = files[h_ind]
    h = field_of(filename)

    run_root = os.path.join(DATA_DIR, "rnn", f"Nt={n_t}", f"run_{run_id}")
    out_path = os.path.join(run_root, "Arithmetic", f"ac_h={h}_key={seed}.npz")
    print(os.path.join(samples_dir, filename), flush=True)
    print(f"Field index {h_ind}, h = {h}, N_t = {n_t}, run {run_id}, key {seed}", flush=True)
    print(f"Devices: {jax.devices()}", flush=True)
    if os.path.exists(out_path):
        print(f"Already finished: {out_path} exists, nothing to do.", flush=True)
        sys.exit(0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    t_start = time.time()

    # ---- weights of the best validation epoch of this run ----
    model_dir = os.path.join(run_root, "Model", "8x8", h)
    steps = [d for d in os.listdir(model_dir) if d.isdigit()]
    assert len(steps) == 1, f"expected exactly one checkpoint in {model_dir}, found {steps}"
    epoch = int(steps[0])
    model = GRNN_2D(nh=NH, K=K, RNN=GRU_2D_tens)
    template = model.init(jax.random.key(0), jnp.zeros((4, NX, NY)))
    params = ocp.StandardCheckpointer().restore(os.path.abspath(os.path.join(model_dir, steps[0], "default")), template)

    split = np.load(os.path.join(run_root, "Splits", f"split_h={h}_key={seed}.npz"))
    result = np.load(os.path.join(run_root, "Results", f"result_h={h}_key={seed}.npz"))
    assert str(split["source"]) == filename, (str(split["source"]), filename)
    assert int(result["best_epoch"]) == epoch, (int(result["best_epoch"]), epoch)

    # ---- test samples of this run, in the saved order ----
    lines = split["test"]
    n = int(os.environ.get("AC_N_SAMPLES", len(lines)))      # AC_N_SAMPLES: only for quick tests
    lines = lines[:n]
    data = np.loadtxt(os.path.join(samples_dir, filename), dtype=np.float32)
    assert data.shape[1] == SYS_SIZE, data.shape
    assert np.intersect1d(lines, split["train"]).size == 0 and np.intersect1d(lines, split["val"]).size == 0
    file_rows = data[lines]                                  # as stored in the file (MPS snake order)
    grid = snake_to_grid(file_rows, n_rows=NX, n_cols=NY)    # site order of the training
    symbols = grid.astype(np.int64)
    assert symbols.min() >= 0 and symbols.max() < K
    print(f"Weights: epoch {epoch} from {model_dir}; {n} test samples (of {len(split['test'])})", flush=True)

    prob_fn = jax.jit(lambda p, x: model.apply(p, x, method=model.probability_dist))
    log_q_fn = jax.jit(lambda p, x: model.apply(p, x))

    def conditionals(x):
        return coding_pdf(in_chunks(prob_fn, params, x).astype(np.float64))

    # ---- the model is the one of the result file: same log q on the same samples ----
    log_q = in_chunks(log_q_fn, params, grid).astype(np.float64)
    saved = result["test_log_q"][:n].astype(np.float64)
    bits = SYS_SIZE * np.log(2)
    diff = np.abs(log_q - saved)
    print(f"log q against the result file: median |difference| {np.median(diff):.1e}, max {diff.max():.1e}; "
          f"cross-entropy {-log_q.mean() / bits:.6f} (here) and {-saved.mean() / bits:.6f} (result file) bits per site", flush=True)
    assert np.median(diff) < 1e-3, "weights or samples are not those of the result file"
    assert abs(log_q.mean() - saved.mean()) / bits < 1e-4, "weights or samples are not those of the result file"

    # ---- conditionals of every site of every sample, and the distribution the coder uses ----
    order = rnn_site_order(NX, NY)
    assert sorted(order) == [(nx, ny) for nx in range(NX) for ny in range(NY)]   # every site exactly once
    pdfs = conditionals(grid)                                # (n, Nx, Ny, K)
    assert np.isfinite(pdfs).all() and pdfs.min() >= EPS and np.abs(pdfs.sum(axis=-1) - 1).max() < 1e-12
    log_q_coding = np.log(np.take_along_axis(pdfs, symbols[..., None], axis=-1)[..., 0]).sum(axis=(1, 2))
    print(f"Conditionals computed: {time.time() - t_start:.0f} s since start. Smallest RNN conditional "
          f"{in_chunks(prob_fn, params, grid[:CHUNK]).min():.1e} (first chunk); "
          f"floor changes the cross-entropy by {(log_q - log_q_coding).mean() / bits:+.1e} bits per site", flush=True)

    results = dict(h=float(h), run=run_id, key=seed, train_size=n_t, best_epoch=epoch, n_samples=n,
                   source=filename, eps=EPS, n_decode=min(N_DECODE, n),
                   site_order="lattice grid (rnn_2d_dataset.snake_to_grid), coded in the generation order of the RNN (rnn_2d_compress.rnn_site_order)",
                   log_q=log_q, log_q_coding=log_q_coding)
    summary = []

    for base, precision in CODERS:
        t0 = time.time()
        lengths = np.zeros(n, np.int32)
        first_codes = []
        for m in range(n):
            code = encode_sample(symbols[m], pdfs[m], order, base, precision)
            lengths[m] = len(code)
            if m < N_DECODE:
                first_codes.append(code)
        t_enc = time.time() - t0

        # decoding check: the first code words must give back the original file lines
        decoded = decode_samples(conditionals, first_codes, order, base, precision, NX, NY)
        n_ok = int((decoded == grid[:len(first_codes)]).all(axis=(1, 2)).sum())
        back_in_file_order = np.array_equal(grid_to_snake(decoded), file_rows[:len(first_codes)])
        print(f"base {base}, precision {precision}: decoding check {n_ok} of {len(first_codes)} samples recovered exactly, "
              f"equal to the file lines: {back_in_file_order}", flush=True)
        if n_ok != len(first_codes) or not back_in_file_order:
            raise RuntimeError(f"decoding check failed for base {base}: {n_ok} of {len(first_codes)}")

        size_bits = lengths * np.log2(base)                  # compressed size of each sample in bits
        excess = size_bits + log_q_coding / np.log(2)        # size minus -log2 of the coding probability
        assert np.abs(excess).max() < 2 * np.log2(base) + 1, f"code length far from -log q: {excess.min()}, {excess.max()}"
        mean = size_bits.mean() / SYS_SIZE
        err = size_bits.std() / SYS_SIZE / np.sqrt(n)
        print(f"base {base}, precision {precision}: {mean:.6f} +- {err:.6f} bits per site (mean and standard error over {n} samples); "
              f"minus -log2 q: {excess.mean() / SYS_SIZE:+.6f} bits per site, single samples {excess.min():+.2f} to {excess.max():+.2f} bits; "
              f"coding time {t_enc:.0f} s", flush=True)

        results[f"length_base{base}"] = lengths              # digits of every code word
        results[f"precision_base{base}"] = precision
        results[f"decoded_ok_base{base}"] = n_ok
        summary.append(f"AC_base{base}={mean}, AC_base{base}_err={err}")

    print(f"Final: Nt={n_t}, run={run_id}, key={seed}, h={h}, best_epoch={epoch}, n={n}, "
          f"cross_entropy={-log_q.mean() / bits}, cross_entropy_coding={-log_q_coding.mean() / bits}, "
          + ", ".join(summary) + f", total time {time.time() - t_start:.0f} s", flush=True)

    # written last: its presence marks the field as finished
    np.savez(out_path, **results)
