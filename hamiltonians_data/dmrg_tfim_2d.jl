using Distributed
@everywhere using ITensors, ITensorMPS, NPZ, SharedArrays

@everywhere function run_dmrg_TFIM_2D(; Lx::Int, Ly::Int, h::Float64, Maxdim::Int, nsweeps::Int, Cutoff::Float64)
    J = 1.0
    # Site indices
    sites = siteinds("S=1/2", Lx*Ly; conserve_qns=false)


    # Snake‐mapping function
    snake_index(x, y, Lx) = isodd(y) ?
        (y-1)*Lx + x :
        y*Lx - x + 1

    # Build the 2D TFIM Hamiltonian (periodic in x, open in y) via AutoMPO
    ampo = AutoMPO()
    for y in 1:Ly, x in 1:Lx
        i  = snake_index(x, y, Lx)
        # transverse field
        ampo += -h * 2, "Sx", i
        # horizontal coupling (wrap in x)
        xp = x % Lx + 1
        j  = snake_index(xp, y, Lx)
        ampo += -J * 4, "Sz", i, "Sz", j
        # vertical coupling (open in y)
        if y != Ly
            yp = y % Ly + 1
            j2 = snake_index(x, yp, Lx)
            ampo += -J * 4, "Sz", i, "Sz", j2
        end
    end
    H = MPO(ampo, sites)
    
    # — Initial MPS —
    psi0 = productMPS(sites, "Up")
    
    # — DMRG sweeps schedule —
    sweeps = Sweeps(nsweeps)
    maxdim!(sweeps,Maxdim)
    cutoff!(sweeps,Cutoff)

    # — Run DMRG —
    Start_t = time()
    energy, psi = dmrg(H, psi0, sweeps; outputlevel=1)
    End_t = time()
    println("Ground‑state energy = ", energy)
    println("runtime: ", End_t - Start_t)

    return energy, psi

end


@everywhere function save_mps_tensors(ψ; filename::String="mps_tensors.npz")
    """
    Extracts MPS tensors in (left-leg, physical-leg, right-leg) order 
    and saves them as a .npz file for compatibility with NumPy.
    
    Arguments:
      ψ        : an MPS (MatrixProductState) from ITensors.jl
      filename : output filename (default: "mps_tensors.npz")
    """
    tensors_dict = Dict{String,Any}()
    N = length(ψ)
    
    for n in 1:N
        T = ψ[n]
        # Get the physical index for site n.
        site = siteind(ψ, n)
        
        # For boundary sites, the tensor may be two-indexed.
        # For non-boundaries we use the link indices.
        if n == 1
            # First site: missing left index.
            right = linkind(ψ, n)
            # Convert T with order (physical, right) then add a left dummy axis.
            T_array = Array(T, site, right)
            T_array = reshape(T_array, 1, size(T_array,1), size(T_array,2))
        elseif n == N
            # Last site: missing right index.
            left = linkind(ψ, n-1)
            T_array = Array(T, left, site)
            T_array = reshape(T_array, size(T_array,1), size(T_array,2), 1)
        else
            # Middle sites: should have three indices.
            left = linkind(ψ, n-1)
            right = linkind(ψ, n)
            # Reorder T to (left, physical, right)
            T_array = Array(T, left, site, right)
        end
        
        tensors_dict["T_$n"] = T_array
    end
    
    npzwrite(filename, tensors_dict)
    println("MPS tensors saved to $filename")
end


    
if abspath(PROGRAM_FILE) == @__FILE__
    bondim_list = [240,250,260,270, 290, 300, 320, 340, 350, 400, 420, 450]
    bondim      = bondim_list[12]   # 450: fixed bond dimension of the generated data sets

    # Parameters of the generated data sets
    Lx     = parse(Int, ARGS[1])   # data sets exist for 6x6, 8x8, 10x10 and 12x12
    Ly     = parse(Int, ARGS[2])
    N      = 60
    h_list = collect(range(1.0, 5.0, length=N))

    # Output: <repo>/data/TFIM_2D/L=<Lx>x<Ly>/
    data_dir        = normpath(joinpath(@__DIR__, "..", "data", "TFIM_2D", "L=$(Lx)x$(Ly)"))
    path_MPS        = joinpath(data_dir, "tensors")
    path_extrafiles = joinpath(data_dir, "observables")
    mkpath(path_MPS)
    mkpath(path_extrafiles)

    m = SharedArray{Float64}(N)   # magnetization per site, sum(<Sz>)/(Lx*Ly)

    @sync @distributed for n in eachindex(h_list)
        h = h_list[n]

        E, ψ = run_dmrg_TFIM_2D(
        Lx      = Lx,
        Ly      = Ly,
        h       = h,
        Maxdim  = bondim,
        nsweeps = 30,
        Cutoff  = 1e-10,
        )

        m[n] = 1/(Lx*Ly) * sum(expect(ψ, "Sz"))

        save_mps_tensors(ψ, filename=joinpath(path_MPS, "mps_tensors_h=" * string(round(h; digits=2)) * ".npz"))
    end

    npzwrite(joinpath(path_extrafiles, "Magnetization_L=$(Lx)x$(Ly)_N=$(N).npz"), magnetization = m)
end

