import torch
import time
import numpy as np
import os
import glob
import argparse
import torch.multiprocessing as mp

# All inputs and outputs live in <repo>/data/<model>/L=<size>/
DATA_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))

# Hamiltonian parameter grids of the DMRG codes: model -> [parameter name, parameter values]
PARAM_GRID = {
    'TFIM_1D': ['h', np.round(np.linspace(0.6, 2, 80), 2)],
    'XXZ_1D': ['delta', np.round(np.append(np.linspace(-2, 2, 80), np.linspace(2, 3, 20)[1:]), 3)],
    'TFIM_2D': ['h', np.round(np.linspace(1, 5, 60), 2)],
}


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

def sampling(mps_L, M, batch_size, rank):

    """
    Args:
        mps_L : list of MPS tensors (left canonicalized)
        M: POVM matrices
        batch_size: number of samples per batch
        rank: GPU index
    Returns:
        state: measurement outcomes
        logP: list of log-probabilities corresponding to the outcomes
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

    return state, logP



def worker(rank, MPS_L, M, batch_size, task_queue, result_queue):

    device = f"cuda:{rank}"
    torch.cuda.set_device(device)

    # Keep the worker alive to handle multiple jobs
    while True:
        task = task_queue.get()
        if task == "shutdown":
            print(f"Worker {rank} shutting down.")
            break
        elif isinstance(task, tuple) and task[0] == "generate":
            _, job_id = task
            # Move pinned CPU tensors to GPU
            device_mps_L = [t.to(device, non_blocking=True) for t in MPS_L]
            device_M = M.to(device, non_blocking=True)
            state_rank, logP_rank = sampling(device_mps_L, device_M, batch_size, rank)
            result_queue.put((job_id, state_rank.numpy(force=True), logP_rank.numpy(force=True)))  # Move back to CPU for collection
        else:
            print(f"Worker {rank} received unknown task: {task}")

    return


def batch_sampling(model, size, prm_ind, M_basis, batch_size, num_chunks):

    param, prm_list = PARAM_GRID[model]
    mp.set_start_method("spawn", force=True)

    world_size = torch.cuda.device_count()
    GPU_idx = np.arange(world_size)

    prm = prm_list[prm_ind]

    size_dir = f'{DATA_ROOT}/{model}/L={size}'
    os.makedirs(f'{size_dir}/batches', exist_ok=True)
    os.makedirs(f'{size_dir}/samples', exist_ok=True)
    os.makedirs(f'{size_dir}/logP', exist_ok=True)

    mps_tensors = np.load(f'{size_dir}/tensors/mps_tensors_{param}={prm}.npz')
    L = len(mps_tensors)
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
            args=(rank, mps_gpu_L, M, batch_size, task_queue, result_queue)
        )
        p.start()
        processes.append(p)

    # Generate N batches
    for i in range(num_chunks):
        t1 = time.time()
        for job_id in range(world_size):
            task_queue.put(("generate", job_id))

        # Collect results (files are labelled by job_id, since one worker can take several jobs of a chunk)
        for _ in range(world_size):
            job_id, state_result, logP_result = result_queue.get()
            np.save(f'{size_dir}/batches/generated_data_{param}={prm}_Ns={batch_size}_chunk={i}_rank={job_id}.npy', state_result)
            np.save(f'{size_dir}/batches/logP_{param}={prm}_Ns={batch_size}_chunk={i}_rank={job_id}.npy', logP_result)

        t2 = time.time()
        print(f' -- {param} = {prm} -- chunk = {i} -- time = {t2-t1:.3f} --')

    # Shut down all workers
    for _ in range(world_size):
        task_queue.put("shutdown")

    for p in processes:
        p.join()

    # Merge results
    measurement_results = np.load(f'{size_dir}/batches/generated_data_{param}={prm}_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')
    logP_results = np.load(f'{size_dir}/batches/logP_{param}={prm}_Ns={batch_size}_chunk={0}_rank={GPU_idx[0]}.npy')


    for rank in GPU_idx[1:]:
        measurement_results = np.vstack(
            (measurement_results, np.load(f'{size_dir}/batches/generated_data_{param}={prm}_Ns={batch_size}_chunk={0}_rank={rank}.npy')))

        logP_results = np.vstack((logP_results, np.load(f'{size_dir}/batches/logP_{param}={prm}_Ns={batch_size}_chunk={0}_rank={rank}.npy')))


    for i in range(1, num_chunks):
        for rank in GPU_idx:
            measurement_results = np.vstack(
                (measurement_results, np.load(f'{size_dir}/batches/generated_data_{param}={prm}_Ns={batch_size}_chunk={i}_rank={rank}.npy')))

            logP_results = np.vstack(
                (logP_results, np.load(f'{size_dir}/batches/logP_{param}={prm}_Ns={batch_size}_chunk={i}_rank={rank}.npy')))


    # save merged
    np.savetxt(f'{size_dir}/samples/samples_{param}={prm}_Ns={num_chunks * world_size * batch_size}.txt', measurement_results,
               fmt='%d', delimiter=' ')
    np.savetxt(f'{size_dir}/logP/logP_{param}={prm}_Ns={num_chunks * world_size * batch_size}.txt', logP_results,
               delimiter=' ')

    # Delete unmerged results
    for i in range(num_chunks):
        for rank in GPU_idx:
            os.remove(f'{size_dir}/batches/generated_data_{param}={prm}_Ns={batch_size}_chunk={i}_rank={rank}.npy')
            os.remove(f'{size_dir}/batches/logP_{param}={prm}_Ns={batch_size}_chunk={i}_rank={rank}.npy')



if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Sample randomized Pauli measurement shots from the ground-state MPS of one Hamiltonian parameter')
    parser.add_argument('--model', required=True, choices=list(PARAM_GRID),
                        help='Hamiltonian')
    parser.add_argument('--size', required=True,
                        help='System size: L for the 1D models (e.g. 40), LxxLy for the 2D TFIM (e.g. 12x12)')
    parser.add_argument('--index', type=int, required=True,
                        help='Index (starting from 0) of the Hamiltonian parameter in the grid of the model')
    parser.add_argument('--batch_size', type=int, default=10000,
                        help='Shots per GPU and per chunk')
    parser.add_argument('--num_chunks', type=int, default=5,
                        help='Number of chunks; total shots = num_chunks * number of GPUs * batch_size')
    args = parser.parse_args()

    param, prm_list = PARAM_GRID[args.model]
    prm = prm_list[args.index]

    # Check if file exists
    pattern = f'{DATA_ROOT}/{args.model}/L={args.size}/samples/samples_{param}={prm}_Ns=*.txt'

    if glob.glob(pattern):
        print(f"File {pattern} already exists. Skipping batch_sampling.")
    else:
        print(f"File {pattern} not found. Running batch_sampling...")
        total_time = time.time()
        batch_sampling(args.model, args.size, args.index, 'Pauli6', batch_size=args.batch_size, num_chunks=args.num_chunks)
        print(f"Total time: {time.time() - total_time}")
