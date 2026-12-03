using ITensors, ITensorMPS, NPZ

# --- 1. Helper: Save MPS to Disk ---
function save_mps_tensors(ψ, filename="mps_tensors.npz")
    tensors_dict = Dict{String,Any}()
    N = length(ψ)

    for n in 1:N
        T = ψ[n]
        site = siteind(ψ, n)

        if n == 1
            right = linkind(ψ, n)
            T_array = Array(T, site, right)
            T_array = reshape(T_array, 1, size(T_array,1), size(T_array,2))
        elseif n == N
            left = linkind(ψ, n-1)
            T_array = Array(T, left, site)
            T_array = reshape(T_array, size(T_array,1), size(T_array,2), 1)
        else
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
function robust_symmetrize(ψ::MPS, sites, ref_state_str)
    println("\n--- Robust Symmetrization (Z2 Symmetry Fix) ---")
    
    orthogonalize!(ψ, 1)

    # 1. Phase Fixing (Align with the expected classical ground state)
    ψ_ref = productMPS(sites, ref_state_str)
    z_overlap = inner(ψ_ref, ψ)
    println("  -> Overlap with reference state: $z_overlap")

    if abs(z_overlap) > 1e-12
        phase_factor = conj(z_overlap) / abs(z_overlap)
        ψ = phase_factor * ψ
    end

    # 2. Create Flipped State (Z2 partner)
    flipper = MPO(sites, "Sx")
    ψ_flipped = apply(flipper, ψ; cutoff=1E-14)
    noprime!(ψ_flipped)
    normalize!(ψ_flipped) # Reset norm after (1/2)^N scaling from Sx

    orthogonalize!(ψ_flipped, 1)

    # 3. Superposition
    ψ = 0.5 * ψ
    ψ_flipped = 0.5 * ψ_flipped

    safe_maxdim = 300
    println("  -> Adding states to form symmetric superposition...")
    ψ_sym = add(ψ, ψ_flipped; cutoff=1E-16, maxdim=safe_maxdim)

    # 4. Final Normalization & Checks
    normalize!(ψ_sym)
    
    final_mag = sum(expect(ψ_sym, "Sz"))
    println("  -> Final Z Magnetization: $(round(final_mag, digits=5)) (Target: ~0.0)")

    return ψ_sym
end

# --- 3. Main Routine: XXZ OBC ---
function run_dmrg_XXZ_obc(; N::Int, delta::Float64, maxdim::Int, nsweeps::Int, cutoff::Float64)
    sites = siteinds("S=1/2", N)
    ampo = AutoMPO()

    # Open Boundary Conditions: Bonds strictly from 1 to N-1
    for j in 1:N-1
        add!(ampo, 2.0, "S+", j, "S-", j+1)
        add!(ampo, 2.0, "S-", j, "S+", j+1)
        add!(ampo, 4.0 * delta, "Sz", j, "Sz", j+1)
    end
    H = MPO(ampo, sites)

    # Initial Guess based on expected phase
    local ref_state = String[] # explicitly scope variables
    local ψ 
    
    if delta < -1.0
        println("Phase: Ferromagnetic")
        ref_state = ["Up" for j in 1:N]
        ψ = productMPS(sites, ref_state)
    elseif delta > 1.0
        println("Phase: Antiferromagnetic / Neel")
        ref_state = [isodd(j) ? "Up" : "Dn" for j in 1:N]
        ψ = productMPS(sites, ref_state)
    else
        println("Phase: XY / Luttinger Liquid")
        ψ = randomMPS(sites)
    end

    # DMRG Sweeps
    sweeps_maxdim = [2, 4, 8, 16, 32, 50, 100, 100, 150, 150, 200, maxdim]
    energy, ψ = dmrg(H, ψ; nsweeps=nsweeps, maxdim=sweeps_maxdim, cutoff=cutoff, ishermitian=true)
    
    println("Ground state energy: ", energy)

    # Symmetrize ONLY if in the Ferromagnetic phase
    if delta < -1.0 
        mag_z = sum(expect(ψ, "Sz"))
        println("[before symmetrization] Z magnetization: $mag_z")
        
        ψ = robust_symmetrize(ψ, sites, ref_state)

        # Verify physics aren't broken
        energy_sym = inner(ψ', H, ψ)
        println("[Check] Symmetrized Energy:      $energy_sym")
        println("[Check] Energy Difference:       $(abs(energy - energy_sym))")

        if abs(energy - energy_sym) > 1e-4
            println("WARNING: Symmetrization changed the energy significantly!")
        end
    end

    return ψ
end

# --- 4. Observables ---
function entropy_von_neumann(psi::MPS, b::Int; cutoff::Float64=1e-15)
    N = length(psi)
    orthogonalize!(psi, b)
    s = siteinds(psi)
    
    left_inds = (b > 1) ? (linkind(psi, b-1), s[b]) : (s[b],)
    _, S, _ = svd(psi[b], left_inds)

    SvN = 0.0
    d = dim(S, 1)
    for n in 1:d
        p = (S[n, n])^2
        if p > cutoff
            SvN -= p * log(p)
        end
    end
    return SvN
end

function corr_SzSz(psi::MPS, i::Int, j::Int)
    s = siteinds(psi)
    ampo = AutoMPO()
    add!(ampo, 1.0, "Sz", i, "Sz", j)
    O = MPO(ampo, s)
    return real(inner(psi', O, psi))
end

# --- 5. Script Entry Point ---
if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 2
        println("Usage: julia dmrg_xxz_1d.jl <delta_index> <L>")
        exit(1)
    end

    i = parse(Int, ARGS[1])
    L = parse(Int, ARGS[2])

    # Sweep range for XXZ model: 80 points from -2.0 to 2.0, then 19 points up to 3.0
    delta_list = vcat(range(-2.0, 2.0, length=80), range(2.0, 3.0, length=20)[2:end])
    current_delta = delta_list[i]

    println("-- Starting DMRG for L=$L, Delta=$(round(current_delta, digits=3)) --")

    # Run DMRG
    ψ = run_dmrg_XXZ_obc(N=L, delta=current_delta, maxdim=250, nsweeps=40, cutoff=1E-16)

    # Observables
    total_mag = sum(expect(ψ, "Sz"))
    dims = linkdims(ψ)
    b = Int(floor(L/2))
    SvN = entropy_von_neumann(ψ, b)
    
    idx_i = round(Int, L/4)
    idx_j = round(Int, 3*L/4)
    Czz_long = corr_SzSz(ψ, idx_i, idx_j)

    println("-- Total Magnetization: ", total_mag)
    println("Final Bond Dimensions: ", dims)
    println("Entanglement entropy at cut bond $b: S_half = $SvN")
    println("⟨Sz($idx_i) Sz($idx_j)⟩ = $Czz_long")

    # --- Save Data: <repo>/data/XXZ_1D/L=<L>/ ---
    data_dir = normpath(joinpath(@__DIR__, "..", "data", "XXZ_1D", "L=$L"))

    dir_path = joinpath(data_dir, "tensors")
    mkpath(dir_path)
    filename = joinpath(dir_path, "mps_tensors_delta=$(round(current_delta, digits=3)).npz")
    save_mps_tensors(ψ, filename)

    obs_dir = joinpath(data_dir, "observables")
    mkpath(obs_dir)
    obs_filename = joinpath(obs_dir, "obs_delta=$(round(current_delta, digits=3)).npz")
    
    npzwrite(obs_filename, Dict(
        "L" => L,
        "delta" => current_delta,
        "S_half" => SvN,
        "Czz_long" => Czz_long,
        "total_mag_z" => total_mag,
        "bond_dims" => dims
    ))
    println("-- Saved observables to $obs_filename --")
end