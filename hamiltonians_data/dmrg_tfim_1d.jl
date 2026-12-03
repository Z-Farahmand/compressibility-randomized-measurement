using ITensors, ITensorMPS, NPZ

# --- 1. Helper: Save MPS to Disk ---
function save_mps_tensors(ψ, filename="mps_tensors.npz")
    """
    Extracts MPS tensors in (left-leg, physical-leg, right-leg) order 
    and saves them as a .npz file for compatibility with NumPy/Python.
    """
    tensors_dict = Dict{String,Any}()
    N = length(ψ)
    
    for n in 1:N
        T = ψ[n]
        site = siteind(ψ, n) # Physical index
        
        # Identify indices based on position
        if n == 1
            # First site: (physical, right) -> reshape to (1, phys, right)
            right = linkind(ψ, n)
            T_array = Array(T, site, right)
            # Add dummy left index of dimension 1
            T_array = reshape(T_array, 1, size(T_array,1), size(T_array,2))
        elseif n == N
            # Last site: (left, physical) -> reshape to (left, phys, 1)
            left = linkind(ψ, n-1)
            T_array = Array(T, left, site)
            # Add dummy right index of dimension 1
            T_array = reshape(T_array, size(T_array,1), size(T_array,2), 1)
        else
            # Bulk sites: (left, physical, right)
            left = linkind(ψ, n-1)
            right = linkind(ψ, n)
            T_array = Array(T, left, site, right)
        end
        
        tensors_dict["T_$n"] = T_array
    end
    
    npzwrite(filename, tensors_dict)
    println("MPS tensors saved to $filename")
end

# --- 2. Helper: Robust Symmetrization ---
function robust_symmetrize(ψ::MPS, sites_ref)
    println("\n--- Robust Symmetrization (Scale Fix) ---")
    s = siteinds(ψ)

    # 1. Magnetization Check
    mag_z = sum(expect(ψ, "Sz"))
    if mag_z < 0
        println("  -> State is 'Down' (M=$(round(mag_z, digits=3))). Flipping to 'Up'...")
        flipper = MPO(s, "Sx") 
        ψ = apply(flipper, ψ; cutoff=1E-14)
        noprime!(ψ)
        normalize!(ψ) # <--- CRITICAL FIX 1: Reset norm after scaling by (1/2)^N
    end
    
    orthogonalize!(ψ, 1)

    # 2. Phase Fixing
    # Reference "All Up" state
    ref_state_str = ["Up" for n in 1:length(ψ)]
    ψ_ref = productMPS(s, ref_state_str)
    
    z_overlap = inner(ψ_ref, ψ)
    println("  -> Overlap with All-Up: $z_overlap")
    
    if abs(z_overlap) > 1e-12
        phase_factor = conj(z_overlap) / abs(z_overlap)
        ψ = phase_factor * ψ
    end

    # 3. Create Flipped State
    flipper = MPO(s, "Sx")
    ψ_flipped = apply(flipper, ψ; cutoff=1E-14)
    noprime!(ψ_flipped)
    normalize!(ψ_flipped) # <--- CRITICAL FIX 2: Reset norm of the partner state
    
    orthogonalize!(ψ_flipped, 1)

    # DEBUG: Check norms (Should both be 1.0 now)
    println("  -> Norm(ψ): $(norm(ψ)), Norm(ψ_flipped): $(norm(ψ_flipped))")

    # 4. ADDITION
    # Manual scaling for superposition
    ψ = 0.5 * ψ
    ψ_flipped = 0.5 * ψ_flipped
    
    # Standard robust addition
    # safe_maxdim = max(10000, maxlinkdim(ψ)*4)
    safe_maxdim = 250
    println("  -> Adding states...")
    
    ψ_sym = add(ψ, ψ_flipped; cutoff=1E-16, maxdim=safe_maxdim)
    
    # 5. Sanity Check
    pre_norm = norm(ψ_sym)
    println("  -> Norm of superposition: $pre_norm (Target: ~0.707)")
    
    normalize!(ψ_sym)
    
    final_mag = sum(expect(ψ_sym, "Sz"))
    println("  -> Final Mag: $final_mag (Target: ~0.0)")

    return ψ_sym
end

# --- 3. Main Routine: TFIM ---
function run_dmrg_TFIM_pbc(; N::Int, h::Float64, maxdim::Int, nsweeps::Int, cutoff::Float64)
    # Define site indices (spin-1/2 system)
    sites = siteinds("S=1/2", N)
    
    # Define the Hamiltonian using AutoMPO
    ampo = AutoMPO()
    for j in 1:N-1
        add!(ampo, -2 * h, "Sx", j)          
        add!(ampo, -4, "Sz", j, "Sz", j+1) 
    end
    # Periodic Boundary Conditions
    add!(ampo, -2 * h, "Sx", N)
    add!(ampo, -4, "Sz", N, "Sz", 1)
    
    H = MPO(ampo, sites)
    
    # Initial Guess: All Up
    init_state = ["Up" for n in 1:N]
    ψ = productMPS(sites, init_state)

    # Run DMRG
    energy, ψ = dmrg(H, ψ; nsweeps, maxdim=maxdim, cutoff, ishermitian=true)

    println("Ground state energy: ", energy)

    # Robust Symmetrization
    mag_z = sum(expect(ψ, "Sz"))
    println("[before symmetrization] Z magnetization:      $mag_z")
    if h < 1.1
        # This function updates ψ to be the symmetric superposition
        ψ = robust_symmetrize(ψ, sites)
        
        # --- NEW: Calculate Energy of Symmetrized State ---
        # We verify that we haven't 'broken' the physics.
        # The energy should be almost exactly the same as the DMRG energy.
        energy_sym = inner(ψ', H, ψ)
        
        println("[Check] Symmetrized Energy:      $energy_sym")
        println("[Check] Energy Difference:       $(abs(energy - energy_sym))")
        
        if abs(energy - energy_sym) > 1e-4
            println("WARNING: Symmetrization changed the energy significantly!")
        end
    end
    
    return ψ
end


# --- 4. Script Entry Point ---
if abspath(PROGRAM_FILE) == @__FILE__
    # Check for 2 arguments: index and System Size L
    if length(ARGS) < 2
        println("Usage: julia dmrg_tfim_1d.jl <h_index> <L>")
        exit(1)
    end

    i = parse(Int, ARGS[1])
    L = parse(Int, ARGS[2]) # Parse L from command line

    # Sweep range
    h_list = range(0.6, 2, length=80)

    current_h = h_list[i]
    println("-- Starting DMRG for L=$L, h=$(round(current_h, digits=3)) --")

    ψ = run_dmrg_TFIM_pbc(N=L, h=current_h, maxdim=200, nsweeps=40, cutoff=1E-16)

    mag_z = expect(ψ, "Sz")
    total_mag = sum(mag_z)
    println("-- Total Magnetization: ", total_mag)
    dims = linkdims(ψ)
    println("Final Bond Dimensions: ", dims)

    # Output: <repo>/data/TFIM_1D/L=<L>/tensors/
    dir_path = normpath(joinpath(@__DIR__, "..", "data", "TFIM_1D", "L=$L", "tensors"))
    mkpath(dir_path) # Creates directory if it doesn't exist

    filename = joinpath(dir_path, "mps_tensors_h=$(round(current_h, digits=2)).npz")
    save_mps_tensors(ψ, filename)
    println("-- Done! Saved to $filename --")
end