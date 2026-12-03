import os
import argparse
import glob
import numpy as np
import zlib
import gzip
import bz2
import lzma

# Constants
COMPRESSION_METHODS = ['LZ77-Zlib', 'GZIP', 'BZIP2', 'LZMA']
ALPHABET_SIZE = 6

# All inputs and outputs live in <repo>/data/<model>/L=<size>/
DATA_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))

# Hamiltonian parameter grids of the DMRG codes: model -> [parameter name, parameter values]
PARAM_GRID = {
    'TFIM_1D': ['h', np.round(np.linspace(0.6, 2, 80), 2)],
    'XXZ_1D': ['delta', np.round(np.append(np.linspace(-2, 2, 80), np.linspace(2, 3, 20)[1:]), 3)],
    'TFIM_2D': ['h', np.round(np.linspace(1, 5, 60), 2)],
}


def compress_data(arr, compression_method):
    """
    Compress numpy array using specified compression method.

    Args:
        arr: Numpy array to compress
        compression_method: One of 'LZMA', 'LZ77-Zlib', 'GZIP', 'BZIP2'

    Returns:
        Size of compressed data in bytes
    """
    arr_bytes = arr.tobytes()

    if compression_method == "LZMA":
        compressed = lzma.compress(arr_bytes)
    elif compression_method == "LZ77-Zlib":
        zipper = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY)
        compressed = zipper.compress(arr_bytes)
        compressed += zipper.flush()
    elif compression_method == "GZIP":
        compressed = gzip.compress(arr_bytes)
    elif compression_method == "BZIP2":
        compressed = bz2.compress(arr_bytes)
    else:
        raise ValueError(f'Compression method not defined: {compression_method}')

    return len(compressed)


def get_random_string_compress_size(compression_method, sys_size, alph_size):
    """
    Generate random string and compute its compressed size for normalization.

    Args:
        compression_method: Compression algorithm to use
        sys_size: Length of random string
        alph_size: Size of alphabet (0 to alph_size-1)

    Returns:
        Compressed size in bytes
    """
    rand = np.random.randint(0, alph_size, sys_size, dtype=np.uint8)
    return compress_data(rand, compression_method)


def get_compressed_sizes(file_pattern, cache_path, compress_method, system_size, normalization):
    """
    Compute normalized compressed size for all samples in a file.
    Uses caching to avoid recomputation.

    Args:
        file_pattern: Path pattern to data file (can contain wildcards like *)
        cache_path: Path of the file where the normalized sizes are saved
        compress_method: Compression algorithm to use
        system_size: Number of spins
        normalization: 'shot' (random string of each sample) or 'mean' (mean over the random strings)

    Returns:
        Array of normalized compression sizes
    """

    try:
        norm_sizes = np.load(cache_path)
        print(f"Loaded cached results from {cache_path}")
    except FileNotFoundError:
        # Find files matching the pattern
        matching_files = glob.glob(file_pattern)

        if len(matching_files) == 0:
            raise FileNotFoundError(f"No files found matching pattern: {file_pattern}")

        if len(matching_files) > 1:
            print(f"Warning: Multiple files found matching pattern. Using first match:")
            for f in matching_files:
                print(f"  - {f}")

        file_path = matching_files[0]
        print(f"Processing {file_path}")

        # Load data and compress each sample
        data = np.genfromtxt(file_path).astype(np.uint8)
        n_samples = data.shape[0]

        # Compress each row
        sizes = np.array([compress_data(data[i, :], compress_method) for i in range(n_samples)])

        # Generate normalization factors for each sample
        rand_sizes = np.array([
            get_random_string_compress_size(compress_method, system_size, ALPHABET_SIZE)
            for _ in range(n_samples)
        ])

        # Normalize
        if normalization == 'mean':
            rand_sizes = np.mean(rand_sizes)
        norm_sizes = sizes / rand_sizes * np.log2(ALPHABET_SIZE)
        np.save(cache_path, norm_sizes)
        print(f"Saved results to {cache_path}")

    return norm_sizes


def compute_shannon_entropy(file_path, sys_size):
    """
    Compute Shannon entropy from log probability file.

    Args:
        file_path: Path to file containing log probabilities
        sys_size: System size

    Returns:
        Shannon entropy value
    """
    print(f"Computing Shannon entropy from {file_path}")
    log_P = np.genfromtxt(file_path)
    entropy = -np.mean(log_P) / (sys_size * np.log(2))
    return entropy


def get_error_compression_shannon(file_compressed_sizes, compression_method, shannon_entropy):
    """
    Compare Shannon entropy and compressed size at various sample sizes.

    Args:
        file_compressed_sizes: Path to compressed sizes file
        compression_method: Compression method name
        shannon_entropy: Precomputed Shannon entropy value

    Returns:
        Array of [sample_counts, errors]
    """
    print("Computing error between compression and Shannon entropy")
    norm_sizes = np.load(file_compressed_sizes)
    sample_counts = np.arange(10, min(10000, len(norm_sizes)), 100)
    errors = np.zeros_like(sample_counts, dtype=np.float64)

    for i, n in enumerate(sample_counts):
        errors[i] = np.mean(norm_sizes[:n]) - shannon_entropy

    err_vs_n = np.array([sample_counts, errors])
    output_path = file_compressed_sizes.replace('norm_sizes', 'Err_CID-Sh_vs_N')
    np.save(output_path, err_vs_n)
    print(f"Error analysis saved to {output_path}")
    return err_vs_n


def main():
    parser = argparse.ArgumentParser(
        description='Compress randomized measurement shots and analyze compression complexity',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 1D XXZ model, L=80, first value of delta, LZMA
  python zip_compression.py --model XXZ_1D --size 80 --index 0 --compression 3

  # With Shannon entropy error analysis
  python zip_compression.py --model XXZ_1D --size 80 --index 0 --compression 3 --compute_error

  # 2D TFIM, 12x12 lattice, BZIP2, normalized by the mean random-string size
  python zip_compression.py --model TFIM_2D --size 12x12 --index 0 --compression 2 --normalization mean
        """
    )

    parser.add_argument('--model', required=True, choices=list(PARAM_GRID),
                        help='Hamiltonian')

    parser.add_argument('--size', required=True,
                        help='System size: L for the 1D models (e.g. 40), LxxLy for the 2D TFIM (e.g. 12x12)')

    parser.add_argument('--index', type=int, required=True,
                        help='Index (starting from 0) of the Hamiltonian parameter in the grid of the model')

    parser.add_argument('--compression', type=int, required=True, choices=[0, 1, 2, 3],
                        help='Compression method: 0=LZ77-Zlib, 1=GZIP, 2=BZIP2, 3=LZMA')

    parser.add_argument('--normalization', default='shot', choices=['shot', 'mean'],
                        help='Divide the compressed size of each shot by the compressed size of its own random string (shot) '
                             'or by the mean compressed size of the random strings (mean)')

    parser.add_argument('--compute_error', action='store_true',
                        help='Compute error between compression and Shannon entropy')

    parser.add_argument('--logp_path', type=str, default=None,
                        help='Path to log probability file (default: the logP file written by the sampling code)')

    args = parser.parse_args()

    # Extract parameters
    system_size = int(np.prod([int(n) for n in args.size.split('x')]))  # number of spins
    param_name, prm_list = PARAM_GRID[args.model]
    compress_method = COMPRESSION_METHODS[args.compression]

    phys_prm = prm_list[args.index]
    print("=" * 60)
    print(f"Configuration:")
    print(f"  System size: {args.size}")
    print(f"  Physics model: {args.model}")
    print(f"  Parameter: {param_name} = {phys_prm}")
    print(f"  Compression method: {compress_method}")
    print(f"  Normalization: {args.normalization}")
    print(f"  Compute error: {args.compute_error}")
    print("=" * 60)

    # Construct data path
    size_dir = f'{DATA_ROOT}/{args.model}/L={args.size}'
    data_path = f'{size_dir}/samples/samples_{param_name}={phys_prm}_Ns=*.txt'
    norm_name = {'shot': 'norm_sizes', 'mean': 'norm_sizes_mean'}[args.normalization]
    cache_path = f'{size_dir}/compressed_files/{compress_method}/{norm_name}_{param_name}={phys_prm}.npy'

    # Create output directories
    os.makedirs(f'{size_dir}/compressed_files/{compress_method}', exist_ok=True)

    # Process compression
    norm_sizes = get_compressed_sizes(data_path, cache_path, compress_method, system_size, args.normalization)
    print(f"Mean normalized compression size: {np.mean(norm_sizes):.4f}")

    # Compute error if requested
    if args.compute_error:
        if args.logp_path is None:
            # Default path: the logP file written by the sampling code
            logp_path = f'{size_dir}/logP/logP_{param_name}={phys_prm}_Ns=*.txt'
            print(f"No logP path provided, using default: {logp_path}")
        else:
            logp_path = args.logp_path

        if len(glob.glob(logp_path)) == 0:
            print(f"Warning: Log probability file not found at {logp_path}")
            print("Skipping error computation")
        else:
            # Compute Shannon entropy
            shannon_entropy = compute_shannon_entropy(glob.glob(logp_path)[0], system_size)
            print(f"Shannon entropy: {shannon_entropy:.4f}")

            # Compute error
            err_vs_n = get_error_compression_shannon(cache_path, compress_method, shannon_entropy)
            print(f"Error computation complete")

    print("=" * 60)
    print("Processing complete!")


if __name__ == "__main__":
    main()