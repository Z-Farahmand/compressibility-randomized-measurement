import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from arithmetic_coding import Encoder
import time
import os
import glob
import random

# All inputs and outputs live in <repo>/data/<model>/L=<N>/
DATA_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))


class VariationalMonteCarlo(tf.keras.Model):

    # Constructor
    def __init__(self, N, num_hidden, learning_rate, epochs, seed=1234):

        super(VariationalMonteCarlo, self).__init__()

        """ PARAMETERS """

        self.N = N  # Number of spins
        self.nh = num_hidden  # Number of hidden units in the RNN
        self.seed = seed  # Seed of random number generator
        self.epochs = epochs  # Training epochs
        self.K = 6  # Dimension of the local Hilbert space

        # Set the seed of the rng
        # tf.random.set_seed(self.seed)
        seeed = random.random()
        print("Seed: ", seeed)
        tf.random.set_seed(seeed)

        # Optimizer
        self.optimizer = tf.optimizers.Adam(learning_rate, epsilon=1e-8)

        # Build the model RNN
        # RNN layer: N -> nh
        self.rnn = tf.keras.layers.GRU(self.nh, kernel_initializer='glorot_uniform',
                                       return_sequences=True,
                                       return_state=True,
                                       stateful=False)

        # Dense layer: nh - > K
        self.dense = tf.keras.layers.Dense(self.K, activation=tf.nn.softmax,
                                           kernel_regularizer=tf.keras.regularizers.l2(0.001))

    @tf.function(reduce_retracing=True)
    def sample(self, nsamples):
        # Zero initialization for visible and hidden state
        inputs = 0.0 * tf.one_hot(tf.zeros(shape=[nsamples, 1], dtype=tf.int32), depth=self.K)

        hidden_state = tf.zeros(shape=[nsamples, self.nh])

        logP = tf.zeros(shape=[nsamples, ], dtype=tf.float32)

        for j in range(self.N):
            # Run a single RNN cell
            rnn_output, hidden_state = self.rnn(inputs, initial_state=hidden_state)
            # Compute log probabilities
            probs = self.dense(rnn_output)
            log_probs = tf.reshape(tf.math.log(1e-10 + probs), [nsamples, self.K])
            # Sample
            sample = tf.random.categorical(log_probs, num_samples=1)
            if (j == 0):
                samples = tf.identity(sample)
            else:
                samples = tf.concat([samples, sample], axis=1)
            # Feed result to the next cell
            inputs = tf.one_hot(sample, depth=self.K)

            logP = logP + tf.reduce_sum(log_probs * tf.reshape(inputs, (nsamples, self.K)), axis=1)

        return samples, logP

    @tf.function(reduce_retracing=True)
    def logpsi(self, samples):
        # Shift data
        num_samples = tf.shape(samples)[0]
        data = tf.one_hot(samples[:, 0:self.N - 1], depth=self.K)

        x0 = 0.0 * tf.one_hot(tf.zeros(shape=[num_samples, 1], dtype=tf.int32), depth=self.K)
        inputs = tf.concat([x0, data], axis=1)

        hidden_state = tf.zeros(shape=[num_samples, self.nh])
        rnn_output, _ = self.rnn(inputs, initial_state=hidden_state)
        probs = self.dense(rnn_output)

        log_probs = tf.reduce_sum(tf.multiply(tf.math.log(1e-10 + probs), tf.one_hot(samples, depth=self.K)), axis=2)

        return tf.reduce_sum(log_probs, axis=1)

    @tf.function(reduce_retracing=True)
    def probability_dist(self, samples):
        # Shift data
        num_samples = tf.shape(samples)[0]
        data = tf.one_hot(samples[:, 0:self.N - 1], depth=self.K)

        x0 = 0.0 * tf.one_hot(tf.zeros(shape=[num_samples, 1], dtype=tf.int32), depth=self.K)
        inputs = tf.concat([x0, data], axis=1)

        hidden_state = tf.zeros(shape=[num_samples, self.nh])
        rnn_output, _ = self.rnn(inputs, initial_state=hidden_state)
        probs = self.dense(rnn_output)

        return probs


    @tf.function
    def conditional_prob(self, partial_samples):
        """
        Computes conditional probability P(spin_{l+1} | spins_{1:l})

        Args:
            partial_samples: shape (n_samples, l) - partial configurations of first l spins

        Returns:
            probs: shape (n_samples, K) - probability distribution for spin l+1
        """
        num_samples = tf.shape(partial_samples)[0]
        l = tf.shape(partial_samples)[1]

        # One-hot encode the partial samples
        data = tf.one_hot(partial_samples, depth=self.K)

        # Prepend zero input (same as in logpsi)
        x0 = 0.0 * tf.one_hot(tf.zeros(shape=[num_samples, 1], dtype=tf.int32), depth=self.K)
        inputs = tf.concat([x0, data], axis=1)

        # Run RNN through the sequence
        hidden_state = tf.zeros(shape=[num_samples, self.nh])
        rnn_output, _ = self.rnn(inputs, initial_state=hidden_state)

        # Get probabilities at all positions
        all_probs = self.dense(rnn_output)

        # Extract probabilities at position l (which predicts spin l+1)
        # rnn_output has shape (n_samples, l+1, nh), so all_probs has shape (n_samples, l+1, K)
        # We want the prediction at position l (0-indexed)
        conditional_probs = all_probs[:, l, :]

        return conditional_probs


    def compress_sequence(self, sequence, base, precision, verbose=True):
        """
        Compresses a sequence using arithmetic coding with step-wise probabilities.

        Args:
            sequence (np.ndarray): 1D array of symbols (integers) to compress, shape (N,)
            base (int): The base for the arithmetic coder's output digits.
            precision (int): The precision for the internal state of the coder.
            verbose (bool): Whether to print progress for each symbol.

        Returns:
            list[int]: The compressed sequence of digits.
        """
        # Get probability distributions for all positions in the sequence
        # probability_distributions shape: (1, N, K) -> squeeze to (N, K)
        probability_distributions = self.probability_dist(sequence.reshape(1, -1)).numpy()[0]

        if len(sequence) != len(probability_distributions):
            raise ValueError("Length of sequence and probability_distributions must be the same.")

        compressed_code = []
        output_fn = compressed_code.append
        encoder = Encoder(base=base, precision=precision, output_fn=output_fn)

        for idx, (symbol, pdf) in enumerate(zip(sequence, probability_distributions)):
            # Convert numpy float32 to Python float to avoid Decimal conversion issues
            pdf = np.array([float(pdf[k]) for k in range(self.K)])
            if verbose:
                # Limit printing for very long sequences
                if idx < 3 or idx >= len(sequence) - 3:
                    print(f"Encoding symbol {idx}: {symbol}...")
                elif idx == 3:
                    print("...")
            encoder.encode(pdf, symbol)

        encoder.terminate()
        return compressed_code

    def save_model(self, filepath):
        """
        Save the model weights to a file.

        Args:
            filepath: Path to save the model weights (e.g., 'model_weights.h5')
        """
        self.save_weights(filepath)
        print(f"Model weights saved to {filepath}")

    def load_model(self, filepath):
        """
        Load the model weights from a file.

        Args:
            filepath: Path to the saved model weights (e.g., 'model_weights.h5')

        Note:
            The model must be built before loading weights. You can do this by
            calling any method that uses the model (e.g., sample(1) or logpsi).
        """
        if not self.built:
            dummy_input = tf.zeros((1, self.N), dtype=tf.int32)
            _ = self.logpsi(dummy_input)
            self.built = True

        self.load_weights(filepath)
        print(f"Model weights loaded from {filepath}")


class Compressor:
    """
    Trains an RNN to learn the probability distribution of a physical model's
    spin configurations, then uses arithmetic coding for compression.

    Args:
        model (str):      Physical model, either "TFIM_1D" or "XXZ_1D".
        param_val (float): Value of the model parameter (h for TFIM, delta for XXZ).
        N (int):          System size (number of spins).
        lr (float):       Adam learning rate.
        nh (int):         Number of hidden units in the GRU cell.
        bs (int):         Batch size.
        epochs (int):          Maximum number of training epochs.
        Ns (int):              Number of training samples.
        N_test (int):          Number of test samples. Default 1000.
        stop_threshold (float): Early stopping: halt when test loss exceeds its minimum by this amount. Default 0.05.
        seed (int|None):       RNG seed. Defaults to a random seed.
    """

    PARAM_NAME = {"TFIM_1D": "h", "XXZ_1D": "delta"}

    def __init__(self, model, param_val, N, lr, nh, bs, epochs, Ns, N_test=1000,
                 stop_threshold=0.05, verbose=False, no=1, seed=None):
        if model not in self.PARAM_NAME:
            raise ValueError(f"model must be 'TFIM_1D' or 'XXZ_1D', got '{model}'")

        self.model = model
        self.param = self.PARAM_NAME[model]
        self.param_val = param_val
        self.N = N
        self.lr = lr
        self.nh = nh
        self.bs = bs
        self.epochs = epochs
        self.Ns = Ns
        self.N_test = N_test
        self.stop_threshold = stop_threshold
        self.verbose = verbose
        self.no = no
        self.seed = seed if seed is not None else np.random.randint(0, 100000)

        # <repo>/data/<model>/L=<N>/ : samples and logP are read from here, results go to rnn/Nt=<Ns>/
        self.data_dir = os.path.join(DATA_ROOT, model, f"L={N}")
        self.out_dir = os.path.join(self.data_dir, "rnn", f"Nt={Ns}")

        self._load_data()
        self.vmc = VariationalMonteCarlo(N, nh, lr, epochs, self.seed)

        # Training results (populated after train())
        self.loss_train_list = []
        self.loss_test_list = []
        self.best_epoch = None
        self.actual_epochs_run = epochs

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_data(self):
        pattern = os.path.join(self.data_dir, "samples",
                               f"samples_{self.param}={self.param_val}_Ns=*.txt")
        matches = glob.glob(pattern)
        if not matches:
            raise FileNotFoundError(f"No data file found matching pattern:\n  {pattern}")
        data_file = matches[0]
        print(f"Loading data from: {data_file}")
        all_data = np.genfromtxt(data_file).astype('uint8')
        self.all_data = all_data
        perm = np.random.permutation(len(all_data))
        self.data_train = all_data[perm[:self.Ns], :]
        self.data_test  = all_data[perm[self.Ns:self.Ns + self.N_test], :]
        self.data_comp  = all_data[perm[self.Ns + self.N_test:], :]

    # ------------------------------------------------------------------
    # Phase 1: Training
    # ------------------------------------------------------------------

    def train(self):
        """
        Train the RNN model with early stopping on the test loss.
        Once the test loss has increased for the first time, stops when it exceeds
        its minimum by stop_threshold, then identifies the epoch with the minimum test loss.
        Saves the weights, the losses and an entropy-vs-epochs plot.
        """
        vmc = self.vmc
        N   = self.N

        loss_train_list = []
        loss_test_list  = []

        early_stop_triggered = False
        actual_epochs_run    = self.epochs

        t0 = time.time()
        for n in range(1, self.epochs + 1):
            ept    = np.random.permutation(self.data_train)
            nsteps = int(self.Ns / self.bs)

            for i in range(nsteps):
                samples = ept[i * self.bs: i * self.bs + self.bs, :]
                with tf.GradientTape() as tape:
                    logpsi = vmc.logpsi(samples)
                    loss   = -tf.reduce_mean(logpsi)
                gradients = tape.gradient(loss, vmc.trainable_variables)
                vmc.optimizer.apply_gradients(zip(gradients, vmc.trainable_variables))

            # --- per-epoch metrics ---
            loss_test = -tf.reduce_mean(vmc.logpsi(self.data_test))
            loss_test_list.append(float(loss_test) / N / np.log(2))

            loss_train = -tf.reduce_mean(vmc.logpsi(self.data_train))
            loss_train_list.append(float(loss_train) / N / np.log(2))

            if self.verbose:
                print(f"epoch {n}  train = {loss_train_list[-1]:.6f}  test = {loss_test_list[-1]:.6f}")

            # --- early stopping based on test loss ---
            # Once the test loss first increases, keep going until it exceeds
            # the running minimum by stop_threshold, then stop.
            if len(loss_test_list) > 1:
                current_min_test = min(loss_test_list)
                if loss_test_list[-1] > loss_test_list[-2] and not early_stop_triggered:
                    early_stop_triggered = True
                elif early_stop_triggered and loss_test_list[-1] > current_min_test + self.stop_threshold:
                    best_epoch        = int(np.argmin(loss_test_list)) + 1
                    actual_epochs_run = n
                    print(f"[Early stop] Stopped at epoch {n}. "
                          f"Best test loss at epoch {best_epoch} "
                          f"(test loss = {loss_test_list[best_epoch - 1]:.6f})")
                    break

        print(f"Training time: {time.time() - t0:.1f} s  ({actual_epochs_run} epochs)")

        # Store results on self
        self.loss_train_list = loss_train_list
        self.loss_test_list  = loss_test_list
        self.actual_epochs_run = actual_epochs_run
        self.best_epoch = int(np.argmin(loss_test_list)) + 1

        self._save_weights()
        self._save_losses()
        self._plot_training()

    def _save_weights(self):
        # The outer keras Model.built flag is never set because VariationalMonteCarlo
        # has no call() method; force it after ensuring the inner layers are built.
        if not self.vmc.built:
            dummy = tf.zeros((1, self.N), dtype=tf.int32)
            _ = self.vmc.logpsi(dummy)
            self.vmc.built = True
        save_dir = os.path.join(self.out_dir, "rnn_saved", f"no={self.no}")
        os.makedirs(save_dir, exist_ok=True)
        fname = os.path.join(save_dir,
                             f"rnn_{self.param}={self.param_val}_N={self.N}"
                             f"_Ns={self.Ns}_nh={self.nh}.weights.h5")
        self.vmc.save_weights(fname)
        print(f"Model weights saved to '{fname}'")

    def _save_losses(self):
        save_dir = os.path.join(self.out_dir, "rnn_saved", f"no={self.no}")
        os.makedirs(save_dir, exist_ok=True)
        base = os.path.join(save_dir,
                            f"losses_{self.param}={self.param_val}_N={self.N}"
                            f"_Ns={self.Ns}_nh={self.nh}")
        np.save(base + "_train.npy", np.array(self.loss_train_list))
        np.save(base + "_test.npy",  np.array(self.loss_test_list))
        print(f"Loss arrays saved to '{base}_train.npy' and '_test.npy'")

    def _plot_training(self):
        epochs_array = np.arange(1, self.actual_epochs_run + 1)
        plt.figure(figsize=(10, 6))
        plt.plot(epochs_array, self.loss_train_list, label='train')
        plt.plot(epochs_array, self.loss_test_list,  label='test')
        plt.axvline(x=self.best_epoch, color='red', linestyle='--', alpha=0.7,
                    label=f'best epoch ({self.best_epoch})')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Entropy per spin', fontsize=12)
        plt.title(f'Entropy vs Training Epochs  '
                  f'[{self.model}, {self.param}={self.param_val}, N={self.N}]', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plots_dir = os.path.join(self.out_dir, "plots", f"no={self.no}")
        os.makedirs(plots_dir, exist_ok=True)
        fname = os.path.join(plots_dir,
                             f"entropy_vs_epochs_{self.model}_{self.param}={self.param_val}"
                             f"_N={self.N}_Ns={self.Ns}.png")
        plt.savefig(fname, dpi=150)
        print(f"Plot saved as '{fname}'")
        plt.show()
        plt.close()

    # ------------------------------------------------------------------
    # Phase 2: Arithmetic Coding compression
    # ------------------------------------------------------------------

    def compress(self, n_comp=10000):
        """
        Compress n_comp samples (taken from all_data after the training set)
        using arithmetic coding with the trained RNN as the probability model.
        Saves the per-sample CID values to a .npy file.

        Args:
            n_comp (int): Number of samples to compress. Default 10000.

        Returns:
            (float, float): Mean and standard deviation of the per-sample compression lengths (bits/spin).
        """
        vmc = self.vmc
        N   = self.N

        comp_data       = self.data_comp[:n_comp]
        logpsi_comp     = vmc.logpsi(comp_data)
        loss_comp       = -tf.reduce_mean(logpsi_comp)
        print(f"Shannon entropy on compression data (model): "
              f"{float(loss_comp) / N / np.log(2):.6f}")

        comp_list  = []
        ecid_curve = []   # running E(CID) after each sample
        t0 = time.time()
        for count, seq in enumerate(comp_data):
            compressed = vmc.compress_sequence(seq, 6, 32, verbose=False)
            comp_list.append(len(compressed) / N * np.log2(6))
            ecid_curve.append(np.mean(comp_list))
            if count % 1000 == 0:
                print(f"  idx = {count} : E(CID) so far = "
                      f"{ecid_curve[-1]:.4f} ± {np.std(comp_list):.4f}")

        print(f"-- compression time = {time.time() - t0:.1f} s --")
        print(f"E(CID) = {ecid_curve[-1]:.4f} ± {np.std(comp_list):.4f}")

        ecid_dir = os.path.join(self.out_dir, "E_CID", f"no={self.no}")
        os.makedirs(ecid_dir, exist_ok=True)
        fname = os.path.join(ecid_dir,
                             f"CID_{self.model}_{self.param}={self.param_val}"
                             f"_Ns_train={self.Ns}_Ns_comp={len(comp_list)}_AC.npy")
        np.save(fname, comp_list)
        print(f"CID values saved to '{fname}'")

        plt.figure()
        plt.plot(np.arange(1, len(ecid_curve) + 1), ecid_curve)
        plt.xlabel('Number of compressed samples')
        plt.ylabel('E(CID) (bits/spin)')
        plt.title(f'E(CID) convergence  [{self.model}, {self.param}={self.param_val}, N={self.N}]')
        plt.grid('on', alpha=0.3)
        plt.tight_layout()
        plt.show()
        plt.close()

        return np.mean(comp_list), np.std(comp_list)

    # ------------------------------------------------------------------
    # Shannon entropy from exact logP file
    # ------------------------------------------------------------------

    def Shannon_entropy(self):
        """
        Computes the Shannon entropy from the exact log-probability file.
        Loads data/{model}/L={N}/logP/logP_{param}={param_val}_Ns=*.txt
        and returns -mean(logP) / N / log(2)  (bits per spin).
        """
        pattern = os.path.join(self.data_dir, "logP",
                               f"logP_{self.param}={self.param_val}_Ns=*.txt")
        matches = glob.glob(pattern)
        if not matches:
            raise FileNotFoundError(f"No logP file found matching pattern:\n  {pattern}")
        logP_file = matches[0]
        print(f"Loading logP from: {logP_file}")
        logP = np.genfromtxt(logP_file)
        S = -np.mean(logP) / self.N / np.log(2)
        print(f"Shannon entropy = {S:.6f} bits/spin")
        return S


if __name__ == "__main__":

    param_XXZ = np.append(
        np.round(np.linspace(-2.0, 2.0, 80), 3),
        np.round(np.linspace(2.0, 3.0, 20), 3)[1:]
    )
    N = 40
    Ns = 100
    results_dir = os.path.join(DATA_ROOT, "XXZ_1D", f"L={N}", "rnn", f"Nt={Ns}")
    no_runs = 9
    for no in range(no_runs):
        Shannon_ent = np.zeros((2,len(param_XXZ)))
        E_CID_list = np.zeros((3,len(param_XXZ)))
        val_loss_at_best = np.zeros((2,len(param_XXZ)))

        for i in range(len(param_XXZ)):

            print("="*30)
            print(f"Starting experiment #{i+1} -- param = {param_XXZ[i]}")
            t_exp = time.time()
            c = Compressor(
                model     = "XXZ_1D",
                param_val = param_XXZ[i],
                N         = N,
                lr        = 0.001,
                nh        = 20,
                bs        = 100,
                epochs    = 300,
                Ns        = Ns,
                N_test    = 1000,
                verbose   = False,
                no        = no,
                stop_threshold=0.002
            )
            c.train()

            val_loss_at_best[0, i] = param_XXZ[i]
            val_loss_at_best[1, i] = c.loss_test_list[c.best_epoch - 1]

            ### compress AC ###
            E_CID_list[0,i] = param_XXZ[i]
            E_CID_list[1,i], E_CID_list[2,i] = c.compress(n_comp=10000)

            ### Shannon ###
            shannon = c.Shannon_entropy()
            Shannon_ent[1,i] = shannon
            Shannon_ent[0,i] = param_XXZ[i]

            print(f"Experiment #{i+1} (param={param_XXZ[i]}) finished in {time.time() - t_exp:.1f} s")

        # --- save results ---
        os.makedirs(results_dir, exist_ok=True)
        np.save(os.path.join(results_dir, f"E_CID_list_no_{no}.npy"),       E_CID_list)
        np.save(os.path.join(results_dir, f"Shannon_ent_no_{no}.npy"),      Shannon_ent)
        np.save(os.path.join(results_dir, f"val_loss_at_best_no_{no}.npy"), val_loss_at_best)
        print("Results saved.")

        # --- plot ---
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.errorbar(E_CID_list[0], E_CID_list[1], yerr=E_CID_list[2],
                    fmt='o-', capsize=3, label='E(CID)')
        ax.plot(Shannon_ent[0], Shannon_ent[1], 's--', label='Shannon entropy')
        ax.set_xlabel(r'$\delta$', fontsize=13)
        ax.set_ylabel('Entropy per spin (bits)', fontsize=13)
        ax.set_title('E(CID) and Shannon entropy vs XXZ parameter', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        plot_fname = os.path.join(results_dir, f"ECID_vs_delta_XXZ_no_{no}.png")
        fig.savefig(plot_fname, dpi=150)
        print(f"Summary plot saved to '{plot_fname}'")