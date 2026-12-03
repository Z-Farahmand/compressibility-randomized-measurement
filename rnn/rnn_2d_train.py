"""Training of the 2D RNN on 8x8 TFIM measurement samples (bond dimension 450).

  1. train / validation / test sets are disjoint and their indices are saved (rnn_2d_dataset.py);
  2. the best weights (lowest validation loss) are saved, once, at the end of each run;
  3. at the end the best weights are scored on the untouched test set;
  4. the samples are converted from file order (MPS snake) to the lattice grid before
     they reach the RNN, so that both neighbours of every RNN cell are physical nearest
     neighbours (rnn_2d_dataset.snake_to_grid). Weights from these runs need that conversion;
  5. every training-set size and every run writes into its own folder.

usage:  RNN_TRAIN_SIZE=<N_t> python rnn_2d_train.py <field index> [run indices, default 1,2,...,9]
        N_t         : number of training samples (default 30000)
        field index : position in the list of sample files sorted by h (0 = smallest h)
        run index n : uses jax.random.key(111 * n)

Reads samples/ and logP/ in <repo>/data/TFIM_2D/L=8x8/. Run n writes everything into
<repo>/data/TFIM_2D/L=8x8/rnn/Nt=<N_t>/run_<n>/:
        Outputs/keys_<field index>.out          log of this run only
        Model/8x8/<h>/<epoch>/                  best weights (Orbax checkpoint)
        Splits/split_h=<h>_key=<key>.npz        line numbers of train / val / test
        Results/result_h=<h>_key=<key>.npz      losses per epoch and the final numbers
A run whose result file already exists is skipped, so a job can simply be resubmitted.

Batch: 240 samples in total. A training set smaller than 240 is used as one full batch. The
training set must be a whole number of batches, so that exactly N_t samples are used; otherwise
the script stops. For such an N_t set RNN_BATCH_SIZE explicitly.
"""
import os
import shutil
import sys
import time

import numpy as np

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp

from rnn_2d_models import GRNN_2D
from rnn_2d_cells import GRU_2D_tens
from rnn_2d_dataset import create_dataset

# All inputs and outputs live in <repo>/data/TFIM_2D/L=8x8/
DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'TFIM_2D', 'L=8x8'))

NH = 64            # hidden units
K = 6              # outcomes per site
NX = NY = 8
TRAIN_SIZE = int(os.environ.get("RNN_TRAIN_SIZE", 30000))
VAL_SIZE = 10000
# total batch: 240; a smaller training set is one full batch
BATCH_SIZE = int(os.environ.get("RNN_BATCH_SIZE", min(240, TRAIN_SIZE)))
if TRAIN_SIZE % BATCH_SIZE != 0:
    sys.exit(f"N_t = {TRAIN_SIZE} is not a whole number of batches of {BATCH_SIZE}: "
             f"{TRAIN_SIZE % BATCH_SIZE} training samples would be dropped. Set RNN_BATCH_SIZE explicitly.")
LR = 1e-4
EPOCHS = int(os.environ.get("RNN_MAX_EPOCHS", 1000))
N_GEN = 10000      # samples drawn from the model each epoch for the "Generated loss" diagnostic
PATIENCE = 3       # stop after this many consecutive epochs without a new minimum of the validation loss
TEST_CHUNK = 4800
N_RUNS = 9

SYS_SIZE = NX * NY
BITS = SYS_SIZE * np.log(2)   # converts a log-probability of a configuration to bits per site

_run_log = None    # log file of the run that is currently being trained


def log(msg):
    """Print to the job output (all runs of a field) and to the log of the current run."""
    print(msg, flush=True)
    if _run_log is not None:
        _run_log.write(f"{msg}\n")
        _run_log.flush()


class Train(object):
    """Holds the compiled functions. One instance is reused for all runs of a job, so the
    compilation (about 3 minutes) is paid once and not once per run."""

    def __init__(self, epochs, model, optimizer):

        self.epochs = epochs
        self.model = model
        self.optimizer = optimizer

        self.loss = jax.jit(self.loss)
        self.step = jax.jit(self.step)
        self.validation = jax.jit(self.validation)
        self.generated = jax.jit(self.generated)
        self.log_q = jax.jit(self.log_q)

    def loss(self, params, x):
        return -jnp.mean(self.model.apply(params, x))

    def step(self, params, opt_state, sample):
        loss, grads = jax.value_and_grad(self.loss)(params, sample)
        updates, opt_state = self.optimizer.update(grads, opt_state, params)

        params = optax.apply_updates(params, updates)

        return params, opt_state, loss

    def validation(self, params, val_dataset):
        # mean over all validation samples (val_dataset: (n_val, Nx, Ny)), in bits per site
        return -jnp.mean(self.model.apply(params, val_dataset)) / BITS

    def generated(self, params, key):
        _, x = self.model.apply(
            params,
            key=key,
            num_samples=N_GEN,
            Nx=NX,
            Ny=NY,
            method=self.model.sample_and_logP
        )
        return -jnp.mean(x) / BITS, jnp.std(x) / BITS

    def log_q(self, params, x):
        return self.model.apply(params, x)

    def train(self, params, opt_state, dataset, val_dataset, key):

        log(dataset.shape)
        log(val_dataset.shape)

        n_data = dataset.shape[0]
        min_loss_val = 1e6

        # key_v is not used (the validation mean does not depend on the order)
        key_l, key_v, key_g = jax.random.split(key, num=3)
        inc_counter = 0

        best = {"epoch": -1, "val": np.inf, "params": params}
        history = []

        for n in range(self.epochs):
            epoch_time = time.time()
            # the same key is used every epoch (same batch order each epoch)
            perm = jax.random.permutation(key_l, jnp.arange(n_data))

            # validation and generated loss refer to the weights at the START of the epoch
            params_at_val = params
            val = float(self.validation(params, val_dataset))
            log_P_gen, d_log_P_gen = (float(a) for a in self.generated(params, key_g))

            loss = 0.0
            num = 0.0

            for x in dataset[perm]:
                params, opt_state, temp_loss = self.step(params, opt_state, x)

                loss += temp_loss / BITS
                num += 1

            loss = float(loss / num)
            history.append((n, loss, val, log_P_gen, d_log_P_gen))

            log(f"Epoch:{n}, Loss:{loss}, Val:{val}, Minimal val loss:{min_loss_val}, Generated loss:{log_P_gen}, Variance of generated loss:{d_log_P_gen}, Learning rate: {LR}, Total Time:{time.time()-epoch_time}")

            if val < min_loss_val:
                inc_counter = 0
                min_loss_val = val
                # The best weights are kept in memory and written to disk once, after the run
                # (see below). Writing a checkpoint at every new minimum took far longer than
                # the training itself when every epoch is a new minimum (small training sets).
                best = {"epoch": n, "val": val, "params": params_at_val}
                log("New minimum of the validation loss.")
            else:
                inc_counter += 1
                log(f"Minimal validation already achieved, {inc_counter} consecutive increases.")
                if inc_counter == PATIENCE:
                    log(f"{inc_counter} increases counted, stopping training.")
                    break

        return best, np.array(history)

    def score(self, params, x):
        """log q(x) of every configuration in x (natural log), in chunks."""
        out = []
        for i in range(0, len(x), TEST_CHUNK):
            chunk = x[i:i + TEST_CHUNK]
            if len(chunk) < TEST_CHUNK:  # pad the last chunk so that nothing is recompiled
                pad = np.zeros((TEST_CHUNK - len(chunk),) + chunk.shape[1:], chunk.dtype)
                out.append(np.asarray(self.log_q(params, jnp.asarray(np.concatenate([chunk, pad]))))[:len(chunk)])
            else:
                out.append(np.asarray(self.log_q(params, jnp.asarray(chunk))))
        return np.concatenate(out)


def build_model(nh, K, cell, lr):
    model = GRNN_2D(nh=nh, K=K, RNN=cell)
    optimizer = optax.adam(learning_rate=lr)
    return model, optimizer


def initialize_params(model, optimizer, Nx, Ny, key):
    key1, key2 = jax.random.split(key, num=2)
    x = jax.random.randint(key=key, shape=(4, Nx, Ny), minval=0, maxval=5)

    params_in = model.init(key2, x)
    opt_state_in = optimizer.init(params_in)

    return params_in, opt_state_in


def field_of(filename):
    for part in filename.split('_'):
        if part.startswith('h='):
            return part.split('=')[1]
    return None


if __name__ == "__main__":

    h_ind = int(sys.argv[1])
    run_ids = [int(r) for r in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(1, N_RUNS + 1))

    samples_dir = os.path.join(DATA_DIR, "samples")
    files = sorted((f for f in os.listdir(samples_dir) if f.startswith("samples_h=")),
                   key=lambda f: float(field_of(f)))
    filename = files[h_ind]
    samples = os.path.join(samples_dir, filename)
    h = field_of(filename)
    logp_path = os.path.join(DATA_DIR, "logP", filename.replace("samples_h=", "logP_h=", 1))

    devices = jax.devices()
    header = [samples, f"Field index {h_ind}, h = {h}", f"Available {len(devices)} devices:{devices}"]
    for line in header:
        print(line, flush=True)

    init_time = time.time()

    # built once: the compiled functions are shared by all runs of this job
    model, optimizer = build_model(nh=NH, K=K, cell=GRU_2D_tens, lr=LR)
    trainer = Train(epochs=EPOCHS, model=model, optimizer=optimizer)

    for run_id in run_ids:
        seed = 111 * run_id
        run_root = os.path.join(DATA_DIR, "rnn", f"Nt={TRAIN_SIZE}", f"run_{run_id}")
        result_path = os.path.join(run_root, "Results", f"result_h={h}_key={seed}.npz")
        split_path = os.path.join(run_root, "Splits", f"split_h={h}_key={seed}.npz")
        model_dir = os.path.abspath(os.path.join(run_root, "Model", "8x8", f"{h}"))
        log_path = os.path.join(run_root, "Outputs", f"keys_{h_ind}.out")

        if os.path.exists(result_path):
            print(f"Run {run_id} (key {seed}) already finished: {result_path} exists, skipping.", flush=True)
            continue

        for d in (os.path.dirname(result_path), os.path.dirname(split_path), os.path.dirname(log_path)):
            os.makedirs(d, exist_ok=True)
        if os.path.isdir(model_dir):
            shutil.rmtree(model_dir)       # left over from an attempt of this same run that did not finish

        _run_log = open(log_path, "w")
        for line in header:
            _run_log.write(f"{line}\n")

        key = jax.random.key(seed)
        keyI, keyT = jax.random.split(key, num=2)
        log("------------------------------------------------------")
        log(f"Train set size:{TRAIN_SIZE} Validation set size:{VAL_SIZE}")
        log(f"Run {run_id}, key {seed}, hidden units {NH}, learning rate {LR}, batch {BATCH_SIZE}")
        log(f"Output folder: {os.path.abspath(run_root)}")

        checkpointer = ocp.CheckpointManager(
            model_dir,
            options=ocp.CheckpointManagerOptions(create=True, max_to_keep=1)
        )

        params, opt_state = initialize_params(model, optimizer, NX, NY, keyI)

        log(f"Time to initialize model:{time.time()-init_time}")

        ds_time = time.time()

        # one fixed, reproducible split per (field, run)
        split_seed = [seed, int(round(float(h) * 100))]
        train_ds, val_ds, test_ds, idx = create_dataset(path=samples,
                                                        Nx=NX,
                                                        Ny=NY,
                                                        batch_size=BATCH_SIZE,
                                                        train_size=TRAIN_SIZE,
                                                        val_size=VAL_SIZE,
                                                        seed=split_seed,
                                                        split_path=split_path)
        log("Data found")
        log(f"Disjoint split: {len(idx['train'])} train, {len(idx['val'])} validation, {len(idx['test'])} test lines; indices in {split_path}")
        log("Site order: lattice grid (every second row of the MPS snake reversed before the RNN)")

        train_ds = jnp.asarray(train_ds)
        val_ds = jnp.asarray(val_ds)

        log(f"Time to generate datasets:{time.time()-ds_time}")

        train_time = time.time()

        best, history = trainer.train(params=params, opt_state=opt_state, dataset=train_ds, val_dataset=val_ds,
                                      key=keyT)

        log(f"Time to train:{time.time()-train_time}")

        # best weights -> disk, once per run; the folder name is the best epoch
        checkpointer.save(step=best["epoch"], args=ocp.args.StandardSave(best["params"]))
        checkpointer.wait_until_finished()
        checkpointer.close()
        log(f"Best weights (epoch {best['epoch']}) saved in {os.path.join(model_dir, str(best['epoch']))}")

        # ---- final number: best weights on the untouched test set ----
        log_q = trainer.score(best["params"], test_ds)
        test = -log_q.mean() / BITS
        test_err = log_q.std() / BITS / np.sqrt(len(log_q))
        line = (f"Final: Nt={TRAIN_SIZE}, run={run_id}, key={seed}, h={h}, best_epoch={best['epoch']}, best_val={best['val']}, "
                f"last_val={history[-1, 2]}, test={test}, test_err={test_err}, n_test={len(log_q)}")

        results = dict(h=float(h), run=run_id, key=seed, train_size=TRAIN_SIZE, val_size=VAL_SIZE, batch_size=BATCH_SIZE,
                       site_order="lattice grid (rnn_2d_dataset.snake_to_grid)",
                       history=history, best_epoch=best["epoch"], best_val=best["val"], last_val=history[-1, 2],
                       test=test, test_err=test_err, test_log_q=log_q.astype(np.float32))

        if os.path.exists(logp_path):
            # exact log-probability of the same test lines: the difference has a much smaller error
            log_p = np.loadtxt(logp_path)[idx["test"]]
            gap = (log_p - log_q) / BITS
            exact = -log_p.mean() / BITS
            line += f", exact_on_test={exact}, test_gap={gap.mean()}, test_gap_err={gap.std() / np.sqrt(len(gap))}"
            results.update(exact_on_test=exact, test_gap=gap.mean(), test_gap_err=gap.std() / np.sqrt(len(gap)))

        log(line)

        # written last: its presence marks the run as finished
        np.savez(result_path, **results)

        _run_log.close()
        _run_log = None
