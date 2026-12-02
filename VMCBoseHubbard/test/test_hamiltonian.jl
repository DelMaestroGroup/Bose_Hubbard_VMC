# The Hamiltonian interface, the general Jastrow sampler, the exact references and the
# coupling shells (system/hamiltonian.jl, MC/hamiltonian_MC.jl, measurements/exact.jl,
# lattice/coupling_shells.jl). Moved from Pigsfli.jl (test/test_native_vmc.jl), with a
# test Hamiltonian in place of Pigsfli's models.
#
#   1. hop_element + diagonal_energy build, by enumeration, a Hamiltonian whose
#      spectrum matches an independent builder written here from the formula.
#   2. The sampler agrees with exact enumeration of <psi|H|psi> and of its gradient
#      (by finite differences, which share no code with the local energy).
#   2b. A measurement stride (measure_every) keeps the estimates unbiased, a stride
#       longer than a block still returns a measurement, and a stride of 0 is refused.
#   3. coupling_pair_shells follows its documented rule.
#   4. The trust-region driver on a HamiltonianSystem lowers the energy, adaptively,
#      and is reproducible from its seed.

using VMCBoseHubbard: hop_element, diagonal_energy, n_sites, hop_pairs, max_occupation,
    pair_coupling, jastrow_lnpsi

# A Bose-Hubbard model with hopping t on listed bonds (i, j, t), U/2 n(n-1) on site,
# V_ij n_i n_j on listed pairs (i, j, V), occupations capped at `cap`.
struct PairBH <: AbstractHamiltonian
    M::Int
    U::Float64
    bonds::Vector{Tuple{Int,Int,Float64}}
    pairs::Vector{Tuple{Int,Int,Float64}}
    cap::Int
end
VMCBoseHubbard.n_sites(H::PairBH) = H.M
VMCBoseHubbard.max_occupation(H::PairBH) = H.cap
VMCBoseHubbard.hop_pairs(H::PairBH) =
    [p for (i, j, _) in H.bonds for p in ((i, j), (j, i))]
function VMCBoseHubbard.hop_element(H::PairBH, s, d, n)
    (n[s] >= 1 && n[d] < H.cap) || return 0.0
    for (i, j, t) in H.bonds
        ((i, j) == (s, d) || (j, i) == (s, d)) && return -t * sqrt(n[s] * (n[d] + 1))
    end
    return 0.0
end
VMCBoseHubbard.diagonal_energy(H::PairBH, n) =
    sum(H.U / 2 * x * (x - 1) for x in n) + sum((v * n[i] * n[j] for (i, j, v) in H.pairs); init=0.0)
function VMCBoseHubbard.pair_coupling(H::PairBH, i, j)
    V = sum((v for (a, b, v) in H.pairs if (a, b) == (i, j) || (b, a) == (i, j)); init=0.0)
    t = sum((x for (a, b, x) in H.bonds if (a, b) == (i, j) || (b, a) == (i, j)); init=0.0)
    return (V, t)
end

# The Hamiltonian from its formula, on the same basis.
function explicit_H(M, N, cap, U, bonds, pairs)
    basis = fock_basis(M, N, cap)
    idx = Dict(b => k for (k, b) in enumerate(basis))
    H = zeros(length(basis), length(basis))
    for (k, b) in enumerate(basis)
        H[k, k] = sum(U / 2 * n * (n - 1) for n in b) + sum((v * b[i] * b[j] for (i, j, v) in pairs); init=0.0)
        for (i, j, t) in bonds, (s, d) in ((i, j), (j, i))
            (b[s] >= 1 && b[d] < cap) || continue
            c = copy(b)
            c[s] -= 1
            c[d] += 1
            H[idx[c], k] -= t * sqrt(b[s] * (b[d] + 1))
        end
    end
    return H
end
ring(L) = vcat([(i, i + 1, 1.0) for i = 1:L-1], [(1, L, 1.0)])

# <psi|H|psi>/<psi|psi> of the Jastrow vector v on H's basis.
function energy(sys, v, basis, H)
    lp = [jastrow_lnpsi(v, sys.pair_shell, b) for b in basis]
    psi = exp.(lp .- maximum(lp))
    return dot(psi, H * psi) / dot(psi, psi)
end

@testset "interface: spectrum from hop_element and diagonal_energy" begin
    # Soft-core ring with a nearest-neighbour V.
    H = PairBH(6, 3.0, ring(6), [(i, j, 1.0) for (i, j, _) in ring(6)], 4)
    sys = HamiltonianSystem(H, 4, ones(Int, 6, 6))
    @test sys.n_max == 4 && sys.n_shells == 1
    e1 = eigvals(Symmetric(exact_hamiltonian(sys)[2]))
    e2 = eigvals(Symmetric(explicit_H(6, 4, 4, 3.0, ring(6), H.pairs)))
    @test maximum(abs.(e1 .- e2)) < 1e-10

    # Hard-core XXZ ring at the Heisenberg point: H = 2t H_Heis + V L/4.
    H = PairBH(12, 0.0, ring(12), [(i, j, 2.0) for (i, j, _) in ring(12)], 1)
    sys = HamiltonianSystem(H, 6, ones(Int, 12, 12))
    @test eigmin(Symmetric(exact_hamiltonian(sys)[2])) ≈ 2 * -5.387390917 + 6 atol = 1e-8

    # The package's own model: BoseHubbardHamiltonian against the formula.
    lat = Lattice1D(5)
    H = BoseHubbardHamiltonian(1.0, 3.0, lat)
    @test n_sites(H) == 5 && length(hop_pairs(H)) == 10
    sys = HamiltonianSystem(H, 4, ones(Int, 5, 5))
    @test sys.n_max == 4
    e1 = eigvals(Symmetric(exact_hamiltonian(sys)[2]))
    e2 = eigvals(Symmetric(explicit_H(5, 4, 4, 3.0, ring(5), Tuple{Int,Int,Float64}[])))
    @test maximum(abs.(e1 .- e2)) < 1e-10

    @test_throws ArgumentError HamiltonianSystem(H, 4, [1 2; 1 1])
    @test_throws ArgumentError HamiltonianSystem(H, 30, ones(Int, 5, 5); n_max=2)
end

@testset "sampler vs exact enumeration" begin
    H = PairBH(5, 3.0, ring(5), [(i, j, 0.7) for (i, j, _) in ring(5)], 5)
    lat = Lattice1D(5)
    sys = HamiltonianSystem(H, 5, Matrix{Int}(lat.pair_shell))
    v = [0.6, 0.1, -0.05]
    basis, Hm = exact_hamiltonian(sys)
    E = energy(sys, v, basis, Hm)
    h = 1e-5
    g = [(energy(sys, v .+ h .* (1:3 .== k), basis, Hm) -
          energy(sys, v .- h .* (1:3 .== k), basis, Hm)) / 2h for k = 1:3]
    Ee, ge, Se = exact_vmc(sys, v)
    @test Ee ≈ E atol = 1e-10
    @test maximum(abs.(ge .- g)) < 1e-5
    @test issymmetric(Se) && minimum(eigvals(Symmetric(Se))) > -1e-10
    r = MC_integration(sys, JastrowWavefunction(v); num_walkers=50, num_MC_steps=12000,
                       num_equil_steps=1000, block_size=100, rng=Xoshiro(3))
    @test r isa VMCResults
    @test abs(r.mean_energy - E) < 4 * r.sem_energy
    @test all(abs.(r.gradient .- g) .< 4.5 .* r.gradient_standard_error)
    @test 0 < r.acceptance_ratio < 1
    @test r.metric ≈ r.metric'
    @test r.mean_kinetic + r.mean_potential ≈ r.mean_energy

    # The Bose-Hubbard model through both paths: the general sampler's exact energy is
    # the energy the System sampler estimates.
    BH = BoseHubbardHamiltonian(1.0, 3.0, lat)
    Ebh, _, _ = exact_vmc(HamiltonianSystem(BH, 5, Matrix{Int}(lat.pair_shell)), v)
    Random.seed!(4)
    rs = MC_integration(System(1.0, 3.0, 5, lat), JastrowWavefunction(v), 5; num_walkers=100,
                        num_MC_steps=6000, num_equil_steps=1000, block_size=100, progress=false)
    @test abs(rs.mean_energy - Ebh) < 5 * rs.sem_energy
end

@testset "measurement stride" begin
    H = PairBH(6, 3.0, ring(6), [(i, j, 0.5) for (i, j, _) in ring(6)], 6)
    lat = Lattice1D(6)
    sys = HamiltonianSystem(H, 6, Matrix{Int}(lat.pair_shell))
    v = [0.7, 0.05, -0.1, 0.02]
    Ee, ge, _ = exact_vmc(sys, v)
    for st in (1, 3, 6)
        r = MC_integration(sys, JastrowWavefunction(v); num_walkers=60, num_MC_steps=20000,
                           num_equil_steps=1000, block_size=200, measure_every=st, rng=Xoshiro(11 + st))
        @test abs(r.mean_energy - Ee) < 4 * r.sem_energy
        @test all(abs.(r.gradient .- ge) .< 4.5 .* r.gradient_standard_error)
        @test r.mean_kinetic + r.mean_potential ≈ r.mean_energy
    end
    # The default stride is a quarter sweep; a stride longer than a block leaves some
    # blocks empty, which add nothing.
    r = MC_integration(sys, JastrowWavefunction(v); num_walkers=20, num_MC_steps=3000,
                       num_equil_steps=500, block_size=50, measure_every=120, rng=Xoshiro(5))
    @test isfinite(r.mean_energy) && r.num_samples == 20 * (2500 ÷ 120)
    @test_throws ArgumentError MC_integration(sys, JastrowWavefunction(v); measure_every=0)
end

@testset "coupling_pair_shells: equal couplings share a shell" begin
    # An open six-site chain, uniform hopping, a 1/r^3 interaction between every pair:
    # the coupled shells are the five distances, strongest first.
    bonds = [(i, i + 1, 1.0) for i = 1:5]
    H = PairBH(6, 2.0, bonds, [(i, j, 1.0 / (j - i)^3) for i = 1:6 for j = i+1:6], 6)
    ps = coupling_pair_shells(H)
    @test ps == ps' && all(ps[i, i] == 1 for i = 1:6)
    @test maximum(ps) == 6
    @test all(ps[i, j] == 1 + abs(i - j) for i = 1:6, j = 1:6 if i != j)
    # Capped: five coupled keys into two shells, consecutive in strength.
    ps2 = coupling_pair_shells(H; max_shells=3)
    @test maximum(ps2) == 3
    @test ps2[1, 2] == ps2[1, 3] == ps2[1, 4] && ps2[1, 5] == ps2[1, 6] && ps2[1, 2] != ps2[1, 6]
    # Without a pair interaction, an uncoupled pair is keyed by its graph distance.
    Hb = PairBH(6, 2.0, bonds, Tuple{Int,Int,Float64}[], 6)
    psb = coupling_pair_shells(Hb)
    @test all(psb[i, j] == 1 + abs(i - j) for i = 1:6, j = 1:6 if i != j)
    # The package's own model: one bond shell, then the distances beyond it.
    psbh = coupling_pair_shells(BoseHubbardHamiltonian(1.0, 2.0, Lattice1D(6; periodic=false)))
    @test psbh == psb
end

@testset "trust region on a HamiltonianSystem lowers the energy" begin
    H = PairBH(6, 4.0, ring(6), [(i, j, 1.0) for (i, j, _) in ring(6)], 6)
    ps = Matrix{Int}(Lattice1D(6).pair_shell)
    sys = HamiltonianSystem(H, 6, ps)
    @test adaptive_trust_default(sys)
    kw = (num_walkers=50, num_MC_steps=6000, num_equil_steps=1000, block_size=100)
    r = run_trust_region(_ -> sys, sys.n_shells, 4.0, 6, hash(:ring6); kw...)
    basis, Hm = exact_hamiltonian(sys)
    E0 = eigmin(Symmetric(Hm))
    Ev = energy(sys, r.params, basis, Hm)
    E_flat = energy(sys, zeros(length(r.params)), basis, Hm)
    @test E0 < Ev < E_flat
    @test Ev - E0 < 0.25 * (E_flat - E0)
    @test run_trust_region(_ -> sys, sys.n_shells, 4.0, 6, hash(:ring6); kw...).params == r.params
end
