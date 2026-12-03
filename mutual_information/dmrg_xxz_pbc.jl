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

function run_dmrg_XXZ_pbc(; N::Int, delta::Float64, maxdim::Int, nsweeps::Int, cutoff::Float64)
    sites = siteinds("S=1/2", N)

    ampo = AutoMPO()
    for j in 1:N-1
        add!(ampo, 2.0,         "S+", j, "S-", j+1)
        add!(ampo, 2.0,         "S-", j, "S+", j+1)
        add!(ampo, 4.0 * delta, "Sz", j, "Sz", j+1)
    end
    # Periodic boundary terms
    add!(ampo, 2.0,         "S+", N, "S-", 1)
    add!(ampo, 2.0,         "S-", N, "S+", 1)
    add!(ampo, 4.0 * delta, "Sz", N, "Sz", 1)

    H = MPO(ampo, sites)

    # XY / Luttinger liquid phase: random MPS is the right initialization
    ψ = randomMPS(sites)

    sweeps_maxdim = [50, 80, 100, 100, 100, 100, 100, 150, 200, 250, 300, maxdim]
    energy, ψ = dmrg(H, ψ; nsweeps=nsweeps, maxdim=sweeps_maxdim, cutoff=cutoff, ishermitian=true)

    println("Ground state energy: ", energy)
    println("Final bond dimensions: ", linkdims(ψ))

    mag_z = sum(expect(ψ, "Sz"))
    println("Z magnetization: $mag_z")

    return ψ
end

if abspath(PROGRAM_FILE) == @__FILE__
    L_list = [30, 40, 50, 60, 70, 80]
    current_delta = -0.5

    for L in L_list
        println("\n-- Starting DMRG for L=$L, delta=$current_delta (XXZ, PBC) --")

        ψ = run_dmrg_XXZ_pbc(N=L, delta=current_delta, maxdim=400, nsweeps=40, cutoff=1E-16)

        println("-- DMRG for L=$L, delta=$current_delta done! --")

        dir_path = normpath(joinpath(@__DIR__, "..", "data", "mutual_information", "XXZ", "L=$L", "tensors"))
        mkpath(dir_path)
        filename = joinpath(dir_path, "mps_tensors_delta=$current_delta.npz")
        save_mps_tensors(ψ, filename)
    end
end
