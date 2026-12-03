import os
import torch
import time
import numpy as np
import torch.multiprocessing as mp
import glob

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'mutual_information', 'TFIM'))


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

def right_canonicalize_svd(mps):
    """
    Perform right-canonicalization of an MPS using full SVD (no truncation).

    Args:
        mps (list of np.ndarray):
            List of tensors A[i] of shape (d_left, d_phys, d_right).

    Returns:
        list of np.ndarray:
            The right-canonicalized MPS (in-place).
    """
    N = len(mps)

    # Sweep from the right end (site N-1) back to site 1
    for i in reversed(range(1, N)):
        A = mps[i]
        d_left, d_phys, d_right = A.shape

        # 1) Reshape A into matrix of shape (d_left, d_phys * d_right)
        A_mat = A.reshape(d_left, d_phys * d_right)

        # 2) Full SVD
        U, S, Vh = np.linalg.svd(A_mat, full_matrices=False)

        # New bond dimension
        k = S.size

        # 3) Absorb U·S into the left neighbor
        US = U @ np.diag(S)                         # shape (d_left, k)
        B_prev = mps[i-1]                           # shape (dL_prev, phys_prev, d_left)
        mps[i-1] = np.tensordot(B_prev, US, axes=(2, 0))
        # → (dL_prev, phys_prev, k)

        # 4) Reshape Vh into the new right‑canonical tensor
        mps[i] = Vh.reshape(k, d_phys, d_right)

    return mps

def sampling(mps_R, mps_L, M, batch_size, rank):

    """
    Args:
        mps_R : list of MPS tensors (right canonicalized)
        mps_L : list of MPS tensors (left canonicalized)
        M: POVM matrices
        batch_size: number of samples per batch
        rank: GPU index
    Returns:
        state: measurement outcomes
        logP: list of log-probabilities corresponding to the outcomes
        logP_R: list of log-probabilities corresponding to right subsystems
        logP_L: list of log-probabilities corresponding to left subsystems
    """

    with torch.no_grad():
        device = torch.device(f"cuda:{rank}")
        L = len(mps_L)  # number of spins
        state = torch.zeros((batch_size, L), dtype=torch.int).to(device)
        mps_gpu = [mps_L[i].to(device, dtype = torch.cdouble) for i in range(L)]
        M_gpu = M.to(device, dtype = torch.cdouble)

        # start from left: sampling last qubit
        mps_povm = torch.einsum('ip,kpq,jq->kij', torch.conj(mps_gpu[-1]), M_gpu, mps_gpu[-1])
        P = torch.einsum('kii->k', mps_povm).real
        P = P / torch.sum(P)
        P_matrix = P.unsqueeze(0).repeat(batch_size, 1)

        # delete unused tensors and empty cache
        del mps_gpu[-1]
        torch.cuda.empty_cache()

        samples = torch.multinomial(P_matrix, 1)
        state[:, -1] = samples.reshape(-1)
        P_den = (P[state[:, -1]].reshape(-1, 1))
        logP = torch.log(P_matrix[torch.arange(batch_size), state[:, -1]]).reshape(-1, 1)
        logP_R = torch.log(P_matrix[torch.arange(batch_size), state[:, -1]]).reshape(-1, 1)

        # Forming Cumulant
        Cumulant = torch.einsum('ipl,nlm->nipm', torch.conj(mps_gpu[-1]), mps_povm[state[:, -1], :, :])

        # delete unused tensors and empty cache
        del mps_povm
        torch.cuda.empty_cache()

        Cumulant = torch.einsum('kpq,nipm->nkiqm', M_gpu, Cumulant)
        Cumulant = torch.einsum('jqm,nkiqm->nkij', mps_gpu[-1], Cumulant)

        # delete unused tensors and empty cache
        del mps_gpu[-1]
        torch.cuda.empty_cache()

        P_num = torch.einsum('nkii->nk', Cumulant).real
        P_matrix = P_num / P_den
        P_matrix = torch.abs(P_matrix)
        samples = torch.multinomial(P_matrix, 1)
        state[:, -2] = samples.reshape(-1)
        logP = logP + torch.log(P_matrix[torch.arange(batch_size), state[:, -2]]).reshape(-1, 1)
        logP_R = torch.hstack((logP, logP_R))
        P_den = P_num[torch.arange(batch_size), state[:, -2]].reshape(-1, 1)


        for i in range(L - 2, 1, -1):


            Cumulant = torch.einsum('ipl,nlm->nipm', torch.conj(mps_gpu[-1]), Cumulant[torch.arange(batch_size), state[:, i], :, :])
            Cumulant = torch.einsum('kpq,nipm->nkiqm', M_gpu, Cumulant)
            Cumulant = torch.einsum('jqm,nkiqm->nkij', mps_gpu[-1], Cumulant)

            # delete unused tensors and empty cache
            del mps_gpu[-1]
            torch.cuda.empty_cache()

            P_num = torch.einsum('nkii->nk', Cumulant).real
            P_matrix = P_num / P_den
            P_matrix = torch.abs(P_matrix)
            samples = torch.multinomial(P_matrix, 1)
            state[:, i - 1] = samples.reshape(-1)
            logP = logP + torch.log(P_matrix[torch.arange(batch_size), state[:, i - 1]]).reshape(-1, 1)
            logP_R = torch.hstack((logP, logP_R))
            P_den = P_num[torch.arange(batch_size), state[:, i - 1]].reshape(-1, 1)


        Cumulant = torch.einsum('pl,nlm->npm', torch.conj(mps_gpu[0]), Cumulant[torch.arange(batch_size), state[:, 1], :, :])
        Cumulant = torch.einsum('kpq,npm->nkqm', M_gpu, Cumulant)
        P_num = torch.einsum('qm,nkqm->nk', mps_gpu[0], Cumulant).real

        # delete unused tensors and empty cache
        del mps_gpu[0]
        del Cumulant
        torch.cuda.empty_cache()

        P_matrix = P_num / P_den
        P_matrix = P_matrix / torch.sum(P_matrix, axis=1).reshape(-1,1)
        P_matrix = torch.abs(P_matrix)

        state[:, 0] = torch.multinomial(P_matrix, 1).reshape(-1)
        logP = logP + torch.log(P_matrix[torch.arange(batch_size), state[:, 0]]).reshape(-1, 1)
        logP_R = torch.hstack((logP, logP_R))

        ##############################################
        #########           logP_L          ##########
        ##############################################

        mps_gpu = [mps_R[i].to(device, dtype=torch.cdouble) for i in range(L)]

        mps_povm = torch.einsum('pi,kpq,qj->kij', torch.conj(mps_gpu[0]), M_gpu, mps_gpu[0])

        del mps_gpu[0]
        torch.cuda.empty_cache()

        P = torch.einsum('kii->k', mps_povm).real
        P = P / torch.sum(P)
        logP_L = torch.log(P[state[:, 0]]).reshape(-1, 1)
        P_den = P[state[:, 0]].reshape(-1, 1)

        Cumulant = torch.einsum('lpi,nlm->npim', torch.conj(mps_gpu[0]), mps_povm[state[:, 0], :, :])
        Cumulant = torch.einsum('kpq,npim->nkqim', M_gpu, Cumulant)
        Cumulant = torch.einsum('mqj,nkqim->nkij', mps_gpu[0], Cumulant)

        del mps_gpu[0]
        torch.cuda.empty_cache()

        P_num = torch.einsum('nkii->nk', Cumulant).real
        P_matrix = P_num / P_den
        P_matrix = torch.abs(P_matrix)
        logP_L = torch.hstack((logP_L, logP_L[:, 0].reshape(-1, 1) + torch.log(P_matrix[torch.arange(batch_size), state[:, 1]].reshape(-1, 1))))
        P_den = P_num[torch.arange(batch_size), state[:, 1]].reshape(-1, 1)

        for i in range(2, L - 1):

            Cumulant = torch.einsum('lpi,nlm->npim', torch.conj(mps_gpu[0]), Cumulant[torch.arange(batch_size), state[:, i - 1], :, :])
            Cumulant = torch.einsum('kpq,npim->nkqim', M_gpu, Cumulant)
            Cumulant = torch.einsum('mqj,nkqim->nkij', mps_gpu[0], Cumulant)

            del mps_gpu[0]
            torch.cuda.empty_cache()

            P_num = torch.einsum('nkii->nk', Cumulant).real
            P_matrix = P_num / P_den
            P_matrix = torch.abs(P_matrix)
            logP_L = torch.hstack((logP_L, logP_L[:, i - 1].reshape(-1, 1) + torch.log(P_matrix[torch.arange(batch_size), state[:, i]].reshape(-1, 1))))
            P_den = P_num[torch.arange(batch_size), state[:, i]].reshape(-1, 1)

        Cumulant = torch.einsum('lp,nlm->npm', torch.conj(mps_gpu[0]),
                                Cumulant[torch.arange(batch_size), state[:, -2], :, :])
        Cumulant = torch.einsum('kpq,npm->nkqm', M_gpu, Cumulant)
        P_num = torch.einsum('mq,nkqm->nk', mps_gpu[0], Cumulant).real

        del mps_gpu[0]
        del Cumulant
        torch.cuda.empty_cache()

        P_matrix = P_num / P_den
        P_matrix = P_matrix / torch.sum(P_matrix, axis=1).reshape(-1, 1)
        P_matrix = torch.abs(P_matrix)

        logP_L = torch.hstack(
            (logP_L, logP_L[:, -1].reshape(-1, 1) + torch.log(P_matrix[torch.arange(batch_size), state[:, -1]]).reshape(-1, 1)))

    return state, logP, logP_R, logP_L


def worker(rank, MPS_R, MPS_L, M, batch_size, task_queue, result_queue):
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
            device_mps_R = [t.to(device, non_blocking=True) for t in MPS_R]
            device_mps_L = [t.to(device, non_blocking=True) for t in MPS_L]
            device_M = M.to(device, non_blocking=True)

            state_rank, logP_rank, logP_R_rank, logP_L_rank = sampling(device_mps_R, device_mps_L, device_M, batch_size, rank)

            # Return job_id back to main process
            # We use force=True to ensure numpy conversion happens safely
            result_queue.put((rank, job_id, state_rank.numpy(force=True), logP_rank.numpy(force=True),
                              logP_R_rank.numpy(force=True), logP_L_rank.numpy(force=True)))

        else:
            print(f"Worker {rank} received unknown task: {task_data}")

    return

def batch_sampling(h, L, M_basis, batch_size, num_chunks):


    mp.set_start_method("spawn", force=True)

    world_size = torch.cuda.device_count()
    GPU_idx = np.arange(world_size)

    os.makedirs(f"{DATA_DIR}/L={L}/batches", exist_ok=True)

    mps_tensors = np.load(f'{DATA_DIR}/L={L}/tensors/mps_tensors_h={h}.npz')
    mps_list = [mps_tensors[f'T_{i}'] for i in range(1, L + 1)]

    mps = left_canonicalize_qr(mps_list)
    mps[0] = np.reshape(mps[0], (2, mps[0].shape[2]))
    mps[L - 1] = np.reshape(mps[L - 1], (mps[L-1].shape[0], 2))

    mps_gpu_L = [torch.from_numpy(mps[i]).clone().detach().to('cpu', non_blocking=True).pin_memory() for i in
               range(L)]

    # Build right-canonical MPS from the left-canonical form
    mps[0] = mps[0].reshape(1, mps[0].shape[0], mps[0].shape[1])
    mps[L - 1] = mps[L - 1].reshape(mps[L - 1].shape[0], mps[L - 1].shape[1], 1)
    mps_r = right_canonicalize_svd(mps)
    mps_r[0] = mps_r[0].reshape(mps_r[0].shape[1], mps_r[0].shape[2])
    mps_r[L - 1] = mps_r[L - 1].reshape(mps_r[L - 1].shape[0], mps_r[L - 1].shape[1])
    mps_gpu_R = [torch.from_numpy(mps_r[i]).clone().detach().to('cpu', non_blocking=True).pin_memory() for i in range(L)]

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

    elif M_basis == 'Z_basis':
        K = 2
        M = np.zeros((K, 2, 2), dtype=complex);
        M[0, :, :] = np.array([[1., 0.], [0., 0.]])
        M[1, :, :] = np.array([[0., 0.], [0., 1.]])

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
            args=(rank, mps_gpu_R, mps_gpu_L, M, batch_size, task_queue, result_queue)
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
            rank, job_id, state_result, logP_result, logP_R_result, logP_L_result = result_queue.get()

            np.save(f"{DATA_DIR}/L={L}/batches/generated_data_h={h}_rank_Ns={batch_size}_chunk={i}_rank={job_id}.npy", state_result)
            np.save(f'{DATA_DIR}/L={L}/batches/logP_h={h}_rank_Ns={batch_size}_chunk={i}_rank={job_id}.npy', logP_result)
            np.save(f'{DATA_DIR}/L={L}/batches/logP_R_h={h}_rank_Ns={batch_size}_chunk={i}_rank={job_id}.npy', logP_R_result)
            np.save(f'{DATA_DIR}/L={L}/batches/logP_L_h={h}_rank_Ns={batch_size}_chunk={i}_rank={job_id}.npy', logP_L_result)

        t2 = time.time()
        print(f' -- h = {h} -- chunk = {i} -- time = {t2 - t1:.3f} --')

    # Shut down all workers
    for _ in range(world_size):
        task_queue.put("shutdown")

    for p in processes:
        p.join()

    # Merge results
    measurement_results = np.load(f'{DATA_DIR}/L={L}/batches/generated_data_h={h}_rank_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')
    logP_results = np.load(f'{DATA_DIR}/L={L}/batches/logP_h={h}_rank_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')
    logP_R_results = np.load(f'{DATA_DIR}/L={L}/batches/logP_R_h={h}_rank_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')
    logP_L_results = np.load(f'{DATA_DIR}/L={L}/batches/logP_L_h={h}_rank_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')

    for rank in GPU_idx[1:]:
        measurement_results = np.vstack(
            (measurement_results, np.load(f'{DATA_DIR}/L={L}/batches/generated_data_h={h}_rank_Ns={batch_size}_chunk={0}_rank={rank}.npy')))
        logP_results = np.vstack((logP_results, np.load(f'{DATA_DIR}/L={L}/batches/logP_h={h}_rank_Ns={batch_size}_chunk={0}_rank={rank}.npy')))
        logP_R_results = np.vstack((logP_R_results, np.load(f'{DATA_DIR}/L={L}/batches/logP_R_h={h}_rank_Ns={batch_size}_chunk={0}_rank={rank}.npy')))
        logP_L_results = np.vstack((logP_L_results, np.load(f'{DATA_DIR}/L={L}/batches/logP_L_h={h}_rank_Ns={batch_size}_chunk={0}_rank={rank}.npy')))

    for i in range(1, num_chunks):
        for rank in GPU_idx:
            measurement_results = np.vstack(
                (measurement_results, np.load(f'{DATA_DIR}/L={L}/batches/generated_data_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')))
            logP_results = np.vstack(
                (logP_results, np.load(f'{DATA_DIR}/L={L}/batches/logP_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')))
            logP_R_results = np.vstack(
                (logP_R_results, np.load(f'{DATA_DIR}/L={L}/batches/logP_R_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')))
            logP_L_results = np.vstack(
                (logP_L_results, np.load(f'{DATA_DIR}/L={L}/batches/logP_L_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')))


    # save merged
    final_Ns = num_chunks * world_size * batch_size

    final_data_path = f'{DATA_DIR}/L={L}/data/data_h={h}_TFIM_size={L}_Ns={final_Ns}.txt'
    final_logP_path = f'{DATA_DIR}/L={L}/logP/logP_h={h}_TFIM_size={L}_Ns={final_Ns}.txt'
    final_logP_R_path = f'{DATA_DIR}/L={L}/logP_R/logP_R_h={h}_TFIM_size={L}_Ns={final_Ns}.txt'
    final_logP_L_path = f'{DATA_DIR}/L={L}/logP_L/logP_L_h={h}_TFIM_size={L}_Ns={final_Ns}.txt'

    np.savetxt(final_data_path, measurement_results, fmt='%d', delimiter=' ')
    np.savetxt(final_logP_path, logP_results, delimiter=' ')
    np.savetxt(final_logP_R_path, logP_R_results, delimiter=' ')
    np.savetxt(final_logP_L_path, logP_L_results, delimiter=' ')

    print(f"Saved data with total Ns={final_Ns}")

    # Delete unmerged results
    for i in range(num_chunks):
        for rank in GPU_idx:
            os.remove(f'{DATA_DIR}/L={L}/batches/generated_data_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')
            os.remove(f'{DATA_DIR}/L={L}/batches/logP_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')
            os.remove(f'{DATA_DIR}/L={L}/batches/logP_R_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')
            os.remove(f'{DATA_DIR}/L={L}/batches/logP_L_h={h}_rank_Ns={batch_size}_chunk={i}_rank={rank}.npy')


if __name__ == "__main__":

    L_list = [50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    h_list = [1.0]
    batch_confg = [[1000, 25]] * 11

    for i, L in enumerate(L_list):
        os.makedirs(f"{DATA_DIR}/L={L}/data", exist_ok=True)
        os.makedirs(f"{DATA_DIR}/L={L}/logP", exist_ok=True)
        os.makedirs(f"{DATA_DIR}/L={L}/logP_R", exist_ok=True)
        os.makedirs(f"{DATA_DIR}/L={L}/logP_L", exist_ok=True)

        for h in h_list:
            # Define the pattern with a wildcard for Ns
            pattern = f"{DATA_DIR}/L={L}/data/data_h={h}_TFIM_size={L}_Ns=*.txt"

            # glob.glob returns a list of all matching files
            matching_files = glob.glob(pattern)

            if matching_files:
                # If the list isn't empty, at least one file exists
                print(f"Match found: {h}. Skipping batch_sampling.")
                print(f'L = {L}, i={i}, batchsize={batch_confg[i][0]}, num_chunks={batch_confg[i][1]}')
                continue

            print(f"No match for h={h}. Running batch_sampling...")
            total_time = time.time()
            batch_sampling(h, L, 'Pauli6', batch_size=batch_confg[i][0], num_chunks=batch_confg[i][1])
            print(f"Total time: {time.time() - total_time}")
