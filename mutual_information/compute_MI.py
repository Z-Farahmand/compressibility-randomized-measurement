import numpy as np
import os
import glob

BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'mutual_information'))

MODELS = {
    'TFIM': {
        'sizes': [50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150],
        'param_prefix': 'h',
        'param_val': '1.0',
    },
    'XXZ': {
        'sizes': [30, 40, 50, 60, 70, 80],
        'param_prefix': 'delta',
        'param_val': '-0.5',
    },
}


def compute_MI(model, L, param_prefix, param_val, max_samples=None):
    base = f'{BASE}/{model}/L={L}'
    matches = glob.glob(f'{base}/logP/logP_{param_prefix}={param_val}_{model}_size={L}_Ns=*.txt')
    if not matches:
        print(f'  [SKIP] No logP file found for {model} L={L}')
        return None

    Ns = os.path.basename(matches[0]).split('Ns=')[1].replace('.txt', '')

    logP   = np.loadtxt(f'{base}/logP/logP_{param_prefix}={param_val}_{model}_size={L}_Ns={Ns}.txt')
    logP_L = np.loadtxt(f'{base}/logP_L/logP_L_{param_prefix}={param_val}_{model}_size={L}_Ns={Ns}.txt')
    logP_R = np.loadtxt(f'{base}/logP_R/logP_R_{param_prefix}={param_val}_{model}_size={L}_Ns={Ns}.txt')

    if max_samples is not None:
        logP   = logP[:max_samples]
        logP_L = logP_L[:max_samples]
        logP_R = logP_R[:max_samples]

    # Per-sample MI contribution at cut c (left=0..c-1, right=c..L-1):
    #   x_n(c) = logP[n] - logP_L[n, c-1] - logP_R[n, c]
    # Var(x_n) automatically includes all covariance terms between logP,
    # logP_L, logP_R since they are combined sample-by-sample.
    # Error: sigma_MI = std(x_n) / sqrt(N_used)

    N = len(logP)
    MI_arr  = np.empty(L - 1)
    err_arr = np.empty(L - 1)

    for i in range(L - 1):   # cut c = i+1, left=0..i, right=i+1..L-1
        x = logP - logP_L[:, i] - logP_R[:, i + 1]
        MI_arr[i]  = np.mean(x)
        err_arr[i] = np.std(x, ddof=1) / np.sqrt(N)

    return MI_arr, err_arr


def run(max_samples=None):
    suffix = f'_Nsub={max_samples}' if max_samples is not None else ''

    for model, cfg in MODELS.items():
        print(f'\n=== {model} (N={max_samples or "all"}) ===')
        out_dir = f'{BASE}/{model}/MI'
        os.makedirs(out_dir, exist_ok=True)

        for L in cfg['sizes']:
            result = compute_MI(model, L, cfg['param_prefix'], cfg['param_val'],
                                max_samples=max_samples)
            if result is None:
                continue
            MI_arr, err_arr = result

            out_file = f"{out_dir}/MI_{cfg['param_prefix']}={cfg['param_val']}_{model}_size={L}{suffix}.txt"
            np.savetxt(out_file, np.column_stack([MI_arr, err_arr]),
                       header='MI  sigma_MI')
            print(f'  L={L}: max MI = {MI_arr.max():.4f} +/- {err_arr[np.argmax(MI_arr)]:.2e}')


if __name__ == '__main__':
    run(max_samples=None)      # full dataset
