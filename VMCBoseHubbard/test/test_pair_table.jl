# The pair-table Jastrow (wavefunction/pair_table.jl, MC/pair_table_MC.jl). Moved from
# Pigsfli.jl (test/test_rydberg_jastrow.jl and test_vmc_adaptive_step.jl), on a toy
# three-level chain in place of Pigsfli's Rydberg model:
#
#   1. The enumerated energy of the ansatz equals a direct ψᵀHψ/ψᵀψ, its gradient a
#      finite difference, ln ψ the amplitude written out, and the one-hop ratio the
#      direct amplitude ratio.
#   2. The sampled measurement agrees with enumeration.
#   3. The trust-region driver reaches the exact optimum of the ansatz.

using VMCBoseHubbard: pair_table_split, pair_table_tables, pair_table_lnpsi, pair_table_log_hop,
    pair_table_fields!, pair_table_field_change!

# An open chain of L sites with levels 0, 1, 2 at filling N = L. A unit moves between two
# sites r ≤ R apart with an amplitude set by the levels it leaves, (a, b) → (a−1, b+1),
# times 1/r³; amp(2,0) = amp(1,1) makes H symmetric. A level-pair energy V[a+1, b+1]/r⁶ on
# every coupled pair, and a detuning δ on level 0 of site 1 and level 2 of site L.
struct ThreeLevelChain <: AbstractHamiltonian
    L::Int
    R::Int
    delta::Float64
end
const _AMP = Dict((1, 0) => 1.0, (2, 1) => 0.8, (2, 0) => 0.6, (1, 1) => 0.6)
const _VT = [0.0 0.3 0.5; 0.3 1.0 1.4; 0.5 1.4 2.5]
VMCBoseHubbard.n_sites(H::ThreeLevelChain) = H.L
VMCBoseHubbard.max_occupation(::ThreeLevelChain) = 2
VMCBoseHubbard.hop_pairs(H::ThreeLevelChain) =
    [(i, j) for i = 1:H.L for j = 1:H.L if i != j && abs(i - j) <= H.R]
function VMCBoseHubbard.hop_element(H::ThreeLevelChain, s, d, n)
    (n[s] >= 1 && n[d] <= 1 && abs(s - d) <= H.R) || return 0.0
    return -_AMP[(n[s], n[d])] / abs(s - d)^3
end
function VMCBoseHubbard.diagonal_energy(H::ThreeLevelChain, n)
    e = H.delta * ((n[1] == 0) + (n[H.L] == 2))
    for i = 1:H.L, j = i+1:min(H.L, i + H.R)
        e += _VT[n[i]+1, n[j]+1] / (j - i)^6
    end
    return e
end
VMCBoseHubbard.pair_coupling(H::ThreeLevelChain, i, j) =
    abs(i - j) <= H.R ? (1 / abs(i - j)^3, 1 / abs(i - j)^6) : (0.0, 0.0)

function _chain_system(L, R; delta=0.0)
    H = ThreeLevelChain(L, R, delta)
    ps = coupling_pair_shells(H)
    return H, ps, PairTableSystem(H, L, ps, chain_table_pairs(L))
end

@testset "ansatz: enumeration energy, gradient, amplitude and hop ratio" begin
    N = 6
    H, ps, sys = _chain_system(N, N - 1; delta=0.3)
    # One shell per pair distance, on-site included.
    @test maximum(ps) == N && all(ps[i, j] == ps[1, abs(i - j)+1] for i = 1:N, j = 1:N)
    P = pair_table_nparams(sys)
    @test P == N + N + 9
    θ = 0.3 .* randn(MersenneTwister(3), P)
    basis, Hm = exact_hamiltonian(sys)
    @test issymmetric(Hm)
    energy(θ) = begin
        u, T = pair_table_tables(θ, ps, sys.table_pairs, 2)
        lp = [pair_table_lnpsi(u, T, b) for b in basis]
        ψ = exp.(lp .- maximum(lp))
        dot(ψ, Hm * ψ) / dot(ψ, ψ)
    end
    E, g, S = exact_vmc(sys, θ)
    @test E ≈ energy(θ) rtol = 1e-10
    fd = [(energy(θ .+ 1e-5 .* (1:P .== k)) - energy(θ .- 1e-5 .* (1:P .== k))) / 2e-5 for k = 1:P]
    @test maximum(abs.(fd .- g)) < 1e-5 * maximum(abs.(g))
    @test S ≈ S' && eigmin(Symmetric(S)) > -1e-9

    # The amplitude written out: density Jastrow, factorial, fugacity, table.
    u, T = pair_table_tables(θ, ps, sys.table_pairs, 2)
    v, a, W = pair_table_split(θ, N, N)
    n = [2, 0, 1, 1, 2, 0]
    direct =
        -0.5 * sum(v[ps[i, j]] * n[i] * n[j] for i = 1:N, j = 1:N) -
        0.5 * log(2) * count(==(2), n) +
        sum(a .* n) +
        sum(W[n[i]+1, n[i+1]+1] for i = 1:N-1)
    @test pair_table_lnpsi(u, T, n) ≈ direct
    # Every one-unit hop, against the direct amplitude ratio, and the field update.
    F = pair_table_fields!(zeros(N, 3), T, n, 2)
    for s = 1:N, d = 1:N
        s == d && continue
        (n[s] >= 1 && n[d] <= 1) || continue
        n2 = copy(n)
        n2[s] -= 1
        n2[d] += 1
        @test pair_table_log_hop(u, T, F, n, s, d, 1) ≈ pair_table_lnpsi(u, T, n2) - pair_table_lnpsi(u, T, n)
        F2 = copy(F)
        pair_table_field_change!(F2, T, s, n[s], n2[s], 2)
        pair_table_field_change!(F2, T, d, n[d], n2[d], 2)
        @test F2 ≈ pair_table_fields!(zeros(N, 3), T, n2, 2)
    end
    @test_throws ArgumentError pair_table_split(θ[1:end-1], N, N)
    @test_throws ArgumentError PairTableSystem(H, N, ps, [(2, 1)])
end

@testset "sampled measurement agrees with enumeration" begin
    N = 6
    _, _, sys = _chain_system(N, 1)
    θ = 0.3 .* randn(MersenneTwister(1), pair_table_nparams(sys))
    E, g, _ = exact_vmc(sys, θ)
    r = MC_integration(sys, PairTableJastrowWavefunction(θ); num_walkers=100, num_MC_steps=20000,
                       num_equil_steps=2000, block_size=100, measure_every=3, rng=MersenneTwister(7))
    @test abs(r.mean_energy - E) < 4 * r.sem_energy
    @test count(abs.((r.gradient .- g) ./ r.gradient_standard_error) .< 4) >= 0.9 * length(g)
    @test 0 < r.acceptance_ratio < 1
end

@testset "trust region reaches the exact optimum of the ansatz" begin
    # Pass rule, fixed in advance (as in Pigsfli): (E_var − E*) ≤ 1e-3 (E(θ = 0) − E*).
    N = 6
    _, _, sys = _chain_system(N, N - 1; delta=0.5)
    @test adaptive_trust_default(sys)
    P = pair_table_nparams(sys)
    r = run_trust_region(_ -> sys, P, 0.0, sys.n_max, hash(:three_level_6))
    @test all(isfinite, r.params)
    E0, _, _ = exact_vmc(sys, zeros(P))
    _, Estar = optimize_exact(sys)
    E, _, _ = exact_vmc(sys, r.params)
    @test E - Estar <= 1e-3 * (E0 - Estar)
end
