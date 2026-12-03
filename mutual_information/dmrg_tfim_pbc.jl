using ITensors, ITensorMPS, NPZ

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
    normalize!(ψ_flipped)

    orthogonalize!(ψ_flipped, 1)

    # 3. Superposition
    ψ = 0.5 * ψ
    ψ_flipped = 0.5 * ψ_flipped

    safe_maxdim = 300
    println("  -> Adding states to form symmetric superposition...")
    ψ_sym = add(ψ, ψ_flipped; cutoff=1E-16, maxdim=safe_maxdim)

    # 4. Final Normalization
    normalize!(ψ_sym)

    final_mag = sum(expect(ψ_sym, "Sz"))
    println("  -> Final Z Magnetization: $(round(final_mag, digits=5)) (Target: ~0.0)")

    return ψ_sym
end

function run_dmrg_TFIM_pbc(; N::Int, h::Float64, maxdim::Int, nsweeps::Int, cutoff::Float64)
    sites = siteinds("S=1/2", N)

    ampo = AutoMPO()
    for j in 1:N-1
        add!(ampo, -2 * h, "Sx", j)
        add!(ampo, -4,     "Sz", j, "Sz", j+1)
    end
    # Periodic boundary terms
    add!(ampo, -2 * h, "Sx", N)
    add!(ampo, -4,     "Sz", N, "Sz", 1)

    H = MPO(ampo, sites)

    ψ = randomMPS(sites)

    sweeps_maxdim = [50, 80, 100, 100, 100, 100, 100, 150, 200, maxdim]
    energy, ψ = dmrg(H, ψ; nsweeps=nsweeps, maxdim=sweeps_maxdim, cutoff=cutoff, ishermitian=true)

    println("Ground state energy: ", energy)

    # --- Magnetization check & conditional symmetrization ---
    mag_z = sum(expect(ψ, "Sz"))
    println("[before symmetrization] Z magnetization: $mag_z")

    if abs(mag_z) > 1e-4
        println("Magnetization is non-zero → performing Z2 symmetrization...")
        ref_state = ["Up" for _ in 1:N]
        ψ = robust_symmetrize(ψ, sites, ref_state)

        mag_z_after = sum(expect(ψ, "Sz"))
        println("[after symmetrization]  Z magnetization: $mag_z_after")

        energy_sym = real(inner(ψ', H, ψ))
        println("[Check] Symmetrized energy:    $energy_sym")
        println("[Check] Energy difference:     $(abs(energy - energy_sym))")
        if abs(energy - energy_sym) > 1e-4
            println("WARNING: Symmetrization changed the energy significantly!")
        end
    else
        println("Magnetization is ~zero → no symmetrization needed.")
    end

    return ψ
end

if abspath(PROGRAM_FILE) == @__FILE__
    L_list = [50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    h = 1.0

    for L in L_list
        println("\n-- Starting DMRG for L=$L, h=$h (TFIM, PBC) --")

        ψ = run_dmrg_TFIM_pbc(N=L, h=h, maxdim=200, nsweeps=40, cutoff=1E-16)

        println("Final bond dimensions: ", linkdims(ψ))
        println("-- DMRG for L=$L, h=$h done! --")

        dir_path = normpath(joinpath(@__DIR__, "..", "data", "mutual_information", "TFIM", "L=$L", "tensors"))
        mkpath(dir_path)
        filename = joinpath(dir_path, "mps_tensors_h=$h.npz")
        save_mps_tensors(ψ, filename)
    end
end
