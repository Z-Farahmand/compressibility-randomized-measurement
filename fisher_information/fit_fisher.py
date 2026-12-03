import os

import numpy as np

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'fisher_information'))

with np.load(os.path.join(DATA_DIR, "Quantum_Fisher_vs_h.npz")) as qfi_file:
    qfi_sizes = np.asarray(qfi_file["L_size"], dtype=int)
    qfi = np.asarray(qfi_file["cfi_matrix"], dtype=float)

fisher_rows = []
for size in qfi_sizes:
    values = np.asarray(
        np.load(os.path.join(DATA_DIR, f"Fisher_vs_h_N={size}_nchains=10000.npy"), allow_pickle=True),
        dtype=float,
    )
    fisher_rows.append(values[0] / size)
matched_fisher = np.asarray(fisher_rows)
qfi = qfi / qfi_sizes[:, None]

slope = np.sum(qfi * matched_fisher) / np.sum(qfi ** 2)
print(f"F_c/N = {slope:.4f} * F_Q/N")
