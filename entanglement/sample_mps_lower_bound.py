import os
import torch
import time
import numpy as np
import glob
import argparse
import torch.multiprocessing as mp

# All inputs and outputs live in <repo>/data/TFIM_1D/L=<L>/
DATA_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))


def pXp(theta,phi):

    return np.array([[ np.cos(theta/2.0)**2, np.cos(theta/2.0)*np.sin(theta/2.0)*np.exp(-1j*phi)],\
                [ np.cos(theta/2.0)*np.sin(theta/2.0)*np.exp(1j*phi), np.sin(theta/2.0)**2 ]])

def mXm(theta,phi):

    return np.array([[ np.sin(theta/2.0)**2, -np.cos(theta/2.0)*np.sin(theta/2.0)*np.exp(-1j*phi)],\
                [ -np.cos(theta/2.0)*np.sin(theta/2.0)*np.exp(1j*phi), np.cos(theta/2.0)**2 ]])

def left_canonicalize_qr(mps):
    """
    Perform left-canonicalization of an MPS using QR decomposition.

    Args:
        mps (list of np.ndarray): List of tensors, each of shape (d_left, d_phys, d_right).

    Returns:
        list of np.ndarray: The left-canonicalized MPS (in-place update).
    """
    N = len(mps)
    for i in range(N - 1):
        A = mps[i]
        d_left, d_phys, d_right = A.shape
        # Reshape into a 2D matrix for QR: (d_left * d_phys, d_right)
        A_mat = A.reshape(d_left * d_phys, d_right)
        # QR decomposition (reduced form)
        Q, R = np.linalg.qr(A_mat, mode='reduced')
        # Determine new bond dimension
        new_d = Q.shape[1]
        # Reshape Q back into tensor form
        mps[i] = Q.reshape(d_left, d_phys, new_d)
        # Absorb R into the next tensor
        B_next = mps[i + 1]  # shape: (old_d_left, phys_next, d_right_next)
        # Tensordot R (shape new_d x old_d_right) with B_next over the matching leg
        mps[i + 1] = np.tensordot(R, B_next, axes=(1, 0))
        # Resulting shape: (new_d, phys_next, d_right_next)

    return mps

def q_cond_from_pauli6_probs(P_matrix, eps=1e-14):
    """
    Compute one-tangle q = 1 - |r|^2 from conditional Pauli6 probabilities.

    Pauli6 ordering: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z.
    For POVM elements (1/3)|±α><±α|: r_α = 3*(P(+α) - P(-α)).
    """
    if P_matrix.dim() == 1:
        P_matrix = P_matrix.unsqueeze(0)
    P = torch.abs(torch.real(P_matrix))
    P = P / torch.clamp(torch.sum(P, dim=1, keepdim=True), min=eps)
    rx = 3.0 * (P[:, 0] - P[:, 1])
    ry = 3.0 * (P[:, 2] - P[:, 3])
    rz = 3.0 * (P[:, 4] - P[:, 5])
    q  = torch.clamp(1.0 - (rx*rx + ry*ry + rz*rz), min=0.0, max=1.0)
    return q.reshape(-1, 1)


def conditional_entropy_lower_bound(L, q_cond):
    """H(A|B) >= L * (2 + Q_cond) / 3 * log(2)."""
    return (L / 3.0) * (2.0 + float(q_cond)) * np.log(2.0)


def srm_entropy_lower_bound_pauli6(L, q_cond):
    """S_RM = H(B,A) = L*log(3) + H(A|B) lower bound."""
    return L * np.log(3.0) + conditional_entropy_lower_bound(L, q_cond)


def srm_universal_lower_bound_pauli6(L):
    """State-independent Pauli6 lower bound (Q_cond = 0)."""
    return srm_entropy_lower_bound_pauli6(L, 0.0)


def sampling(mps_L, M, batch_size, rank):
    """
    Args:
        mps_L      : list of MPS tensors (left canonicalized)
        M          : POVM matrices
        batch_size : number of samples per batch
        rank       : GPU index
    Returns:
        state  : measurement outcomes,  shape (batch_size, L)
        logP   : log p(x; psi),         shape (batch_size, 1)
        q_cond : Q_cond per sample,      shape (batch_size, 1)
    """

    with torch.no_grad():
        device = torch.device(f"cuda:{rank}")
        L = len(mps_L)
        state  = torch.zeros((batch_size, L), dtype=torch.int).to(device)
        mps_gpu = [mps_L[i].to(device, dtype=torch.cdouble) for i in range(L)]
        M_gpu   = M.to(device, dtype=torch.cdouble)
        idx     = torch.arange(batch_size, device=device)

        # ── Site L-1 (rightmost, no conditioning) ─────────────────────────────
        mps_povm = torch.einsum('ip,kpq,jq->kij', torch.conj(mps_gpu[-1]), M_gpu, mps_gpu[-1])
        P        = torch.einsum('kii->k', mps_povm).real
        P        = P / torch.sum(P)
        P_matrix = P.unsqueeze(0).repeat(batch_size, 1)
        q_sum    = q_cond_from_pauli6_probs(P_matrix)              # (batch_size, 1)
        del mps_gpu[-1]
        torch.cuda.empty_cache()

        samples       = torch.multinomial(P_matrix, 1)
        state[:, -1]  = samples.reshape(-1)
        P_den         = P[state[:, -1]].reshape(-1, 1)
        logP          = torch.log(P_matrix[idx, state[:, -1]]).reshape(-1, 1)

        # ── Site L-2 ───────────────────────────────────────────────────────────
        E_R      = mps_povm[state[:, -1], :, :]                    # (batch, chi, chi)
        Cumulant = torch.einsum('ipl, nlm -> nipm', torch.conj(mps_gpu[-1]), E_R)
        del mps_povm
        torch.cuda.empty_cache()

        Cumulant = torch.einsum('kpq, nipm -> nkiqm', M_gpu, Cumulant)
        Cumulant = torch.einsum('jqm, nkiqm -> nkij', mps_gpu[-1], Cumulant)
        del mps_gpu[-1]
        torch.cuda.empty_cache()

        P_num         = torch.einsum('nkii->nk', Cumulant).real
        P_matrix      = torch.abs(P_num / P_den)
        q_sum         = q_sum + q_cond_from_pauli6_probs(P_matrix)
        samples       = torch.multinomial(P_matrix, 1)
        state[:, -2]  = samples.reshape(-1)
        logP          = logP + torch.log(P_matrix[idx, state[:, -2]]).reshape(-1, 1)
        P_den         = P_num[idx, state[:, -2]].reshape(-1, 1)

        # ── Sites L-3 down to 1 ────────────────────────────────────────────────
        for i in range(L - 2, 1, -1):
            E_R      = Cumulant[idx, state[:, i], :, :]            # (batch, chi, chi)
            Cumulant = torch.einsum('ipl, nlm -> nipm', torch.conj(mps_gpu[-1]), E_R)
            Cumulant = torch.einsum('kpq, nipm -> nkiqm', M_gpu, Cumulant)
            Cumulant = torch.einsum('jqm, nkiqm -> nkij', mps_gpu[-1], Cumulant)
            del mps_gpu[-1]
            torch.cuda.empty_cache()

            P_num          = torch.einsum('nkii->nk', Cumulant).real
            P_matrix       = torch.abs(P_num / P_den)
            q_sum          = q_sum + q_cond_from_pauli6_probs(P_matrix)
            samples        = torch.multinomial(P_matrix, 1)
            state[:, i-1]  = samples.reshape(-1)
            logP           = logP + torch.log(P_matrix[idx, state[:, i-1]]).reshape(-1, 1)
            P_den          = P_num[idx, state[:, i-1]].reshape(-1, 1)

        # ── Site 0 (left boundary) ─────────────────────────────────────────────
        E_R_0    = Cumulant[idx, state[:, 1], :, :]                # (batch, chi, chi)
        Cumulant = torch.einsum('pl, nlm -> npm',  torch.conj(mps_gpu[0]), E_R_0)
        Cumulant = torch.einsum('kpq, npm -> nkqm', M_gpu, Cumulant)
        P_num    = torch.einsum('qm, nkqm -> nk',  mps_gpu[0], Cumulant).real
        del mps_gpu[0], Cumulant
        torch.cuda.empty_cache()

        P_matrix     = torch.abs(P_num / P_den)
        P_matrix     = P_matrix / P_matrix.sum(dim=1, keepdim=True)
        q_sum        = q_sum + q_cond_from_pauli6_probs(P_matrix)
        state[:, 0]  = torch.multinomial(P_matrix, 1).reshape(-1)
        logP         = logP + torch.log(P_matrix[idx, state[:, 0]]).reshape(-1, 1)

        q_cond = q_sum / L                                         # (batch_size, 1)

    return state, logP, q_cond


def worker(rank, MPS_L, M, batch_size, task_queue, result_queue):
    device = f"cuda:{rank}"
    torch.cuda.set_device(device)

    # Keep the worker alive to handle multiple jobs
    while True:
        task_data = task_queue.get()

        # Check for shutdown signal
        if task_data == "shutdown":
            print(f"Worker {rank} shutting down.")
            break

        # Check for generate task tuple: ("generate", job_id)
        elif isinstance(task_data, tuple) and task_data[0] == "generate":
            _, job_id = task_data

            # Move pinned CPU tensors to GPU
            device_mps_L = [t.to(device, non_blocking=True) for t in MPS_L]
            device_M = M.to(device, non_blocking=True)

            state_rank, logP_rank, qcond_rank = sampling(device_mps_L, device_M, batch_size, rank)

            result_queue.put((rank, job_id,
                              state_rank.numpy(force=True),
                              logP_rank.numpy(force=True),
                              qcond_rank.numpy(force=True)))

        else:
            print(f"Worker {rank} received unknown task: {task_data}")

    return

def batch_sampling(h, L, M_basis, batch_size, num_chunks):


    mp.set_start_method("spawn", force=True)

    world_size = torch.cuda.device_count()
    GPU_idx = np.arange(world_size)

    data_dir = f'{DATA_ROOT}/TFIM_1D/L={L}'
    out_dir  = f'{data_dir}/lower_bound'
    os.makedirs(f'{out_dir}/samples',      exist_ok=True)
    os.makedirs(f'{out_dir}/logP',         exist_ok=True)
    os.makedirs(f'{out_dir}/qcond',        exist_ok=True)
    os.makedirs(f'{out_dir}/lower_bounds', exist_ok=True)

    mps_tensors = np.load(f'{data_dir}/tensors/mps_tensors_h={h}.npz')
    mps_list = [mps_tensors[f'T_{i}'] for i in range(1, L + 1)]

    mps = left_canonicalize_qr(mps_list)
    mps[0] = np.reshape(mps[0], (2, mps[0].shape[2]))
    mps[L - 1] = np.reshape(mps[L - 1], (mps[L-1].shape[0], 2))

    mps_gpu_L = [torch.from_numpy(mps[i]).clone().detach().to('cpu', non_blocking=True).pin_memory() for i in
               range(L)]

    del mps_list

    # Measurement operators
    if M_basis == 'Pauli6':
        K = 6
        Ps = np.array([1. / 3., 1. / 3., 1. / 3., 1. / 3., 1. / 3., 1. / 3.])
        M = np.zeros((K, 2, 2), dtype=complex);
        theta = np.pi / 2.0
        M[0, :, :] = Ps[0] * pXp(theta, 0.0)
        M[1, :, :] = Ps[1] * mXm(theta, 0.0)
        M[2, :, :] = Ps[2] * pXp(theta, np.pi / 2.0)
        M[3, :, :] = Ps[3] * mXm(theta, np.pi / 2.0)
        M[4, :, :] = Ps[4] * pXp(0.0, 0.0)
        M[5, :, :] = Ps[5] * mXm(0, 0.0)

        M = torch.from_numpy(M).detach()

    else:
        print("Unknown M_basis")

    # Create multiprocessing Queues
    task_queue = mp.Queue()
    result_queue = mp.Queue()

    # Start persistent worker processes
    processes = []
    for rank in GPU_idx:
        p = mp.Process(
            target=worker,
            args=(rank, mps_gpu_L, M, batch_size, task_queue, result_queue)
        )
        p.start()
        processes.append(p)

    # Generate N batches
    for i in range(num_chunks):
        t1 = time.time()

        # Send tasks with unique job_ids (0 to world_size-1)
        for job_id in range(world_size):
            task_queue.put(("generate", job_id))

        # Collect results
        for _ in range(world_size):
            rank, job_id, state_result, logP_result, qcond_result = result_queue.get()

            np.save(f"{out_dir}/generated_data_h={h}_rank_Ns={batch_size}_chunk={i}_rank={job_id}.npy", state_result)
            np.save(f'{out_dir}/logP_h={h}_rank_Ns={batch_size}_chunk={i}_rank={job_id}.npy', logP_result)
            np.save(f'{out_dir}/qcond_h={h}_rank_Ns={batch_size}_chunk={i}_rank={job_id}.npy', qcond_result)

        t2 = time.time()
        print(f' -- h = {h} -- chunk = {i} -- time = {t2 - t1:.3f} --')

    # Shut down all workers
    for _ in range(world_size):
        task_queue.put("shutdown")

    for p in processes:
        p.join()

    # Merge results
    measurement_results = np.load(f'{out_dir}/generated_data_h={h}_rank_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')
    logP_results        = np.load(f'{out_dir}/logP_h={h}_rank_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')
    qcond_results       = np.load(f'{out_dir}/qcond_h={h}_rank_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')

    for rank in GPU_idx[1:]:
        measurement_results = np.vstack(
            (measurement_results, np.load(f'{out_dir}/generated_data_h={h}_rank_Ns={batch_size}_chunk={0}_rank={rank}.npy')))
        logP_results = np.vstack(
            (logP_results,  np.load(f'{out_dir}/logP_h={h}_rank_Ns={batch_size}_chunk={0}_rank={rank}.npy')))
        qcond_results = np.vstack(
            (qcond_results, np.load(f'{out_dir}/qcond_h={h}_rank_Ns={batch_size}_chunk={0}_rank={rank}.npy')))

    for i in range(1, num_chunks):
        for rank in GPU_idx:
            measurement_results = np.vstack(
                (measurement_results, np.load(f'{out_dir}/generated_data_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')))
            logP_results = np.vstack(
                (logP_results,  np.load(f'{out_dir}/logP_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')))
            qcond_results = np.vstack(
                (qcond_results, np.load(f'{out_dir}/qcond_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')))


    # save merged
    Ns = num_chunks * world_size * batch_size

    np.savetxt(f'{out_dir}/samples/samples_h={h}_Ns={Ns}.txt',
               measurement_results, fmt='%d', delimiter=' ')
    np.savetxt(f'{out_dir}/logP/logP_h={h}_Ns={Ns}.txt',
               logP_results, delimiter=' ')
    np.savetxt(f'{out_dir}/qcond/qcond_h={h}_Ns={Ns}.txt',
               qcond_results, delimiter=' ')

    # Summary estimates and lower bounds
    srm_est    = float(-np.mean(logP_results))
    srm_std    = float(np.std(-logP_results.reshape(-1), ddof=1))
    srm_stderr = float(srm_std / np.sqrt(logP_results.size))
    qcond_est  = float(np.mean(qcond_results))
    qcond_std  = float(np.std(qcond_results.reshape(-1), ddof=1))
    hcond_lb   = conditional_entropy_lower_bound(L, qcond_est)
    srm_lb     = srm_entropy_lower_bound_pauli6(L, qcond_est)
    srm_univ_lb = srm_universal_lower_bound_pauli6(L)
    srm_lb_second = float(-np.log(np.mean(np.exp(logP_results))))
    # d(LB)/d(Q_cond) = L/3 * log(2)
    lb_std     = (L / 3.0) * np.log(2.0) * qcond_std

    # Per-h detail file (keeps stderr for reference)
    detail = np.array([[srm_est, srm_stderr,
                        qcond_est, qcond_std,
                        hcond_lb, hcond_lb / L,
                        srm_lb, srm_lb / L,
                        srm_univ_lb, srm_univ_lb / L,
                        srm_lb_second, srm_lb_second / L]])
    detail_header = ('S_RM  S_RM_stderr  Q_cond  Q_cond_std  '
                     'H_cond_lower_bound  H_cond_lower_bound_per_site  '
                     'S_RM_lower_bound  S_RM_lower_bound_per_site  '
                     'S_RM_universal_lower_bound  S_RM_universal_lower_bound_per_site  '
                     'S_RM_second_lower_bound  S_RM_second_lower_bound_per_site')
    np.savetxt(f'{out_dir}/lower_bounds/lower_bounds_h={h}_Ns={Ns}.txt',
               detail, header=detail_header)

    # Running summary: one row per h, for plotting vs h
    # Columns: h  S_RM  S_RM_std  Q_cond  Q_cond_std  S_RM_LB  S_RM_LB_std  S_RM_univ_LB  Ns  S_RM_second_LB
    row = np.array([[h,
                     srm_est, srm_std,
                     qcond_est, qcond_std,
                     srm_lb, lb_std,
                     srm_univ_lb,
                     Ns,
                     srm_lb_second]])
    summary_path = f'{out_dir}/summary_TFIM_size={L}.txt'
    if not os.path.exists(summary_path):
        hdr = ('h  S_RM  S_RM_std  Q_cond  Q_cond_std  S_RM_LB  S_RM_LB_std  S_RM_univ_LB  Ns  S_RM_second_LB')
        np.savetxt(summary_path, row, header=hdr)
    else:
        with open(summary_path, 'ab') as f:
            np.savetxt(f, row)

    print(f"S_RM={srm_est:.8f} ± {srm_stderr:.2e} | S_RM/L={srm_est/L:.8f}")
    print(f"Q_cond={qcond_est:.8f} ± {qcond_std:.4f}")
    print(f"H(A|B) lower bound/L     = {hcond_lb/L:.8f}")
    print(f"S_RM lower bound/L       = {srm_lb/L:.8f}")
    print(f"Universal S_RM lb/L      = {srm_univ_lb/L:.8f}")
    print(f"Second S_RM lower bound/L = {srm_lb_second/L:.8f}")
    print(f"Saved data with total Ns={Ns}")

    # Delete unmerged chunk files
    for i in range(num_chunks):
        for rank in GPU_idx:
            os.remove(f'{out_dir}/generated_data_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')
            os.remove(f'{out_dir}/logP_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')
            os.remove(f'{out_dir}/qcond_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')



if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Sample randomized Pauli measurement shots from the TFIM ground-state MPS and compute the lower bounds of S_RM')
    parser.add_argument('--size', type=int, required=True,
                        help='System size L')
    parser.add_argument('--batch_size', type=int, default=1050,
                        help='Shots per GPU and per chunk')
    parser.add_argument('--num_chunks', type=int, default=120,
                        help='Number of chunks; total shots = num_chunks * number of GPUs * batch_size')
    args = parser.parse_args()

    L = args.size
    h_list = np.round(np.linspace(0.6, 2, 80), 2)

    for h in h_list:
        # Check if file exists
        pattern = f"{DATA_ROOT}/TFIM_1D/L={L}/lower_bound/samples/samples_h={h}_Ns=*.txt"

        if glob.glob(pattern):
            print(f"File {pattern} already exists. Skipping batch_sampling.")
            continue

        print(f"File {pattern} not found. Running batch_sampling...")
        total_time = time.time()
        batch_sampling(h, L, 'Pauli6', batch_size=args.batch_size, num_chunks=args.num_chunks)
        print(f"Total time: {time.time() - total_time}")
