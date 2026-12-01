# pair_table_MC.jl
#
# Moved from Pigsfli.jl (src/trial_states/pair_table_vmc.jl), written by the Pigsfli
# authors under the MIT licence. The arithmetic and the order of the random draws
# are unchanged, so guides Pigsfli optimized with it reproduce bit for bit.
#
# ── The sampler of the pair-table Jastrow ────────────────────────────────────
#
# The parameters are θ = [v; a; vec(W)], and the log-derivatives are
#
#     O_v[k]   = −½ Σ_{(i,j) in shell k, ordered} n_i n_j
#     O_a[i]   = n_i
#     O_W[c,b] = the number of table pairs (i, j) with (n_i, n_j) = (c, b).
#
# The sampler is the one of hamiltonian_MC.jl: fixed-N Metropolis on |ψ|², one hop
# drawn uniformly from the ordered hop pairs per walker per step. Each walker carries
# the fields F[k, c+1] of the pair table, so a hop ratio is O(1), and its features,
# which an accepted move updates in O(M).
#
# The local energy is evaluated only on the steps that are measured, every
# `measure_every` steps. A step moves one hop per walker, so consecutive steps are
# strongly correlated and measuring each of them buys little; with every pair coupled
# the local energy sums L(L − 1) hops, and evaluating it after every accepted move
# would dominate the cost.

"""
    PairTableSystem(H, N, pair_shell, table_pairs; n_max = min(N, max_occupation(H), 100), hops = hop_pairs(H))

What the sampler of the pair-table Jastrow needs: the Hamiltonian, the particle
number, the cap, the shell table, the table pairs (1-based, i < j) and the hop pairs.
"""
struct PairTableSystem{H<:AbstractHamiltonian}
    ham::H
    N::Int
    n_max::Int
    M::Int
    pair_shell::Matrix{Int}
    n_shells::Int
    table_pairs::Vector{Tuple{Int,Int}}
    site_pairs::Vector{Vector{Int}}        # table-pair indices touching each site
    hops::Vector{Tuple{Int,Int}}
end

function PairTableSystem(
    H::AbstractHamiltonian,
    N::Int,
    pair_shell::AbstractMatrix{Int},
    table_pairs::Vector{Tuple{Int,Int}};
    n_max::Int=min(N, max_occupation(H), VMC_N_MAX_CAP),
    hops::Vector{Tuple{Int,Int}}=hop_pairs(H)
)
    base = HamiltonianSystem(H, N, pair_shell; n_max, hops)   # the shared checks
    M = size(pair_shell, 1)
    site_pairs = [Int[] for _ = 1:M]
    for (p, (i, j)) in enumerate(table_pairs)
        (1 <= i < j <= M) ||
            throw(ArgumentError("table pair ($i, $j) is not an ordered pair of sites 1..$M."))
        push!(site_pairs[i], p)
        push!(site_pairs[j], p)
    end
    return PairTableSystem(
        H,
        N,
        n_max,
        M,
        base.pair_shell,
        base.n_shells,
        copy(table_pairs),
        site_pairs,
        base.hops
    )
end

pair_table_nparams(sys::PairTableSystem) = pair_table_nparams(sys.n_shells, sys.M, sys.n_max)

mutable struct _PairTableWalker
    n::Vector{Int}
    F::Matrix{Float64}
    P::Vector{Int}
    Wc::Vector{Int}
end

# The pair-table count index of levels (c, b), column-major as vec(W).
@inline _pt_widx(c::Int, b::Int, nl::Int) = c + 1 + nl * b

function _pt_counts!(Wc::Vector{Int}, sys::PairTableSystem, n)
    fill!(Wc, 0)
    nl = sys.n_max + 1
    @inbounds for (i, j) in sys.table_pairs
        Wc[_pt_widx(n[i], n[j], nl)] += 1
    end
    return Wc
end

function _refresh!(w::_PairTableWalker, sys::PairTableSystem, T)
    pair_table_fields!(w.F, T, w.n, sys.n_max)
    _shell_sums!(w.P, sys.pair_shell, w.n)
    _pt_counts!(w.Wc, sys, w.n)
    return w
end

# Apply the accepted hop s → d (one unit) to the walker's fields, features and occupations.
function _move!(w::_PairTableWalker, sys::PairTableSystem, T, s::Int, d::Int)
    n = w.n
    ps = sys.pair_shell
    M = sys.M
    nl = sys.n_max + 1
    @inbounds begin
        # Shell sums, exactly as for the density Jastrow.
        for j = 1:M
            nj = n[j]
            nj == 0 && continue
            w.P[ps[d, j]] += 2 * nj
            w.P[ps[s, j]] -= 2 * nj
        end
        w.P[ps[d, d]] += 1
        w.P[ps[s, s]] += 1
        w.P[ps[s, d]] -= 2
        # Table-pair counts: remove every pair touching s or d, move, put them back.
        for p in sys.site_pairs[s]
            i, j = sys.table_pairs[p]
            w.Wc[_pt_widx(n[i], n[j], nl)] -= 1
        end
        for p in sys.site_pairs[d]
            i, j = sys.table_pairs[p]
            (i == s || j == s) && continue
            w.Wc[_pt_widx(n[i], n[j], nl)] -= 1
        end
        pair_table_field_change!(w.F, T, s, n[s], n[s] - 1, sys.n_max)
        n[s] -= 1
        pair_table_field_change!(w.F, T, d, n[d], n[d] + 1, sys.n_max)
        n[d] += 1
        for p in sys.site_pairs[s]
            i, j = sys.table_pairs[p]
            w.Wc[_pt_widx(n[i], n[j], nl)] += 1
        end
        for p in sys.site_pairs[d]
            i, j = sys.table_pairs[p]
            (i == s || j == s) && continue
            w.Wc[_pt_widx(n[i], n[j], nl)] += 1
        end
    end
    return w
end

"""
    local_energy(sys::PairTableSystem, u, T, n, F) -> (E_L, kinetic, diagonal)

The local energy of configuration `n` for the tables `(u, T)` of a pair-table
Jastrow, given the fields `F` of `n`.
"""
function local_energy(sys::PairTableSystem, u, T, n::Vector{Int}, F)
    K = 0.0
    @inbounds for (s, d) in sys.hops
        (n[s] >= 1 && n[d] < sys.n_max) || continue
        el = hop_element(sys.ham, s, d, n)
        el == 0.0 && continue
        K += el * exp(pair_table_log_hop(u, T, F, n, s, d, 1))
    end
    V = diagonal_energy(sys.ham, n)
    return K + V, K, V
end

# The feature vector O = ∂ ln ψ / ∂θ of a walker, written into column `col` of `O`.
@inline function _pt_features!(
    O::AbstractMatrix{Float64},
    col::Int,
    w::_PairTableWalker,
    sys::PairTableSystem
)
    K = sys.n_shells
    M = sys.M
    @inbounds begin
        for k = 1:K
            O[k, col] = -0.5 * w.P[k]
        end
        for i = 1:M
            O[K+i, col] = w.n[i]
        end
        for x = 1:length(w.Wc)
            O[K+M+x, col] = w.Wc[x]
        end
    end
    return O
end

"""
    MC_integration(sys::PairTableSystem, wf::PairTableJastrowWavefunction; num_walkers = 200,
                   num_MC_steps = 30000, num_equil_steps = 5000, block_size = 200,
                   measure_every = 1, rng = default_rng()) -> VMCResults

One VMC measurement of the pair-table Jastrow `wf.theta` on `sys`. `block_size`
counts measured steps; the error bars come from the scatter of the block means.
"""
function MC_integration(
    sys::PairTableSystem,
    wf::PairTableJastrowWavefunction;
    num_walkers::Int=200,
    num_MC_steps::Int=30000,
    num_equil_steps::Int=5000,
    block_size::Int=200,
    measure_every::Int=1,
    rng::AbstractRNG=Random.default_rng()
)
    theta = wf.theta
    P = pair_table_nparams(sys)
    length(theta) == P ||
        error("MC_integration: theta has $(length(theta)) entries, the ansatz $P.")
    u, T = pair_table_tables(theta, sys.pair_shell, sys.table_pairs, sys.n_max)
    M = sys.M
    nl = sys.n_max + 1
    walkers = [
        _refresh!(
            _PairTableWalker(
                _random_configuration(rng, M, sys.N, sys.n_max),
                zeros(M, nl),
                zeros(Int, sys.n_shells),
                zeros(Int, nl * nl)
            ),
            sys,
            T
        ) for _ = 1:num_walkers
    ]
    hops = sys.hops
    nh = length(hops)

    Omat = zeros(P, num_walkers)
    onesW = ones(num_walkers)
    Ev = zeros(num_walkers)
    Tv = zeros(num_walkers)
    Vv = zeros(num_walkers)
    bE = 0.0
    bT = 0.0
    bV = 0.0
    bO = zeros(P)
    bEO = zeros(P)
    bOO = zeros(P, P)
    tO = zeros(P)
    tEO = zeros(P)
    tOO = zeros(P, P)
    tE = 0.0
    tT = 0.0
    tV = 0.0
    blocks_E = Float64[]
    blocks_T = Float64[]
    blocks_V = Float64[]
    blocks_O = Vector{Vector{Float64}}()
    blocks_EO = Vector{Vector{Float64}}()
    nsamp = 0
    in_block = 0
    accepted = 0
    attempted = 0

    for step = 1:num_MC_steps
        for w in walkers
            attempted += 1
            nh == 0 && continue
            s, d = @inbounds hops[rand(rng, 1:nh)]
            n = w.n
            if n[s] >= 1 && n[d] < sys.n_max
                lr = 2.0 * pair_table_log_hop(u, T, w.F, n, s, d, 1)
                if lr >= 0.0 || rand(rng) < exp(lr)
                    _move!(w, sys, T, s, d)
                    accepted += 1
                end
            end
        end
        (step <= num_equil_steps || (step - num_equil_steps) % measure_every != 0) && continue
        for (c, w) in enumerate(walkers)
            Ev[c], Tv[c], Vv[c] = local_energy(sys, u, T, w.n, w.F)
            _pt_features!(Omat, c, w, sys)
        end
        bE += sum(Ev)
        bT += sum(Tv)
        bV += sum(Vv)
        mul!(bO, Omat, onesW, 1.0, 1.0)
        mul!(bEO, Omat, Ev, 1.0, 1.0)
        mul!(bOO, Omat, transpose(Omat), 1.0, 1.0)
        in_block += 1
        if in_block == block_size
            cnt = block_size * num_walkers
            push!(blocks_E, bE / cnt)
            push!(blocks_T, bT / cnt)
            push!(blocks_V, bV / cnt)
            push!(blocks_O, bO ./ cnt)
            push!(blocks_EO, bEO ./ cnt)
            tE += bE
            tT += bT
            tV += bV
            tO .+= bO
            tEO .+= bEO
            tOO .+= bOO
            nsamp += cnt
            bE = bT = bV = 0.0
            fill!(bO, 0.0)
            fill!(bEO, 0.0)
            fill!(bOO, 0.0)
            in_block = 0
            # Re-derive the floating fields from the occupations once per block.
            for w in walkers
                pair_table_fields!(w.F, T, w.n, sys.n_max)
            end
        end
    end

    acceptance = attempted > 0 ? accepted / attempted : 0.0
    nb = length(blocks_E)
    if nb == 0 || !isfinite(tE)
        return VMCResults(
            Inf, Inf, Inf, Inf, Inf, Inf, Float64[], Float64[],
            fill(NaN, P), fill(Inf, P), fill(NaN, P, P),
            0, acceptance, Float64[], attempted - accepted
        )
    end
    Em = tE / nsamp
    Om = tO ./ nsamp
    EOm = tEO ./ nsamp
    OOm = tOO ./ nsamp
    g = 2.0 .* (EOm .- Em .* Om)
    S = OOm .- Om * Om'
    S = 0.5 .* (S .+ S')
    sem(x) = length(x) > 1 ? _sample_std(x) / sqrt(length(x)) : Inf
    gb = [2.0 .* (blocks_EO[b] .- Em .* blocks_O[b] .- blocks_E[b] .* Om .+ Em .* Om) for b = 1:nb]
    seg = nb > 1 ? [_sample_std(getindex.(gb, k)) / sqrt(nb) for k = 1:P] : fill(Inf, P)
    return VMCResults(
        Em, sem(blocks_E),
        tT / nsamp, sem(blocks_T),
        tV / nsamp, sem(blocks_V),
        Float64[], Float64[],
        g, seg, S,
        nsamp, acceptance, blocks_E, attempted - accepted
    )
end

# The trust-region driver's measurement of this system. `measure_every` is fixed per system.
vmc_measure(sys::PairTableSystem, theta, n_max::Int; kw...) =
    MC_integration(sys, PairTableJastrowWavefunction(theta); measure_every=max(1, sys.M ÷ 2), kw...)

"""
    exact_vmc(sys::PairTableSystem, theta) -> (energy, gradient, metric)

`⟨ψ|H|ψ⟩/⟨ψ|ψ⟩`, its gradient and the SR metric of the pair-table Jastrow `theta`, by
exact enumeration of the fixed-N basis, with the features summed from scratch. The
reference the sampler is tested against.
"""
function exact_vmc(sys::PairTableSystem, theta::AbstractVector{Float64})
    P = pair_table_nparams(sys)
    u, T = pair_table_tables(theta, sys.pair_shell, sys.table_pairs, sys.n_max)
    basis = fock_basis(sys.M, sys.N, sys.n_max)
    lw = [2 * pair_table_lnpsi(u, T, b) for b in basis]
    wts = exp.(lw .- maximum(lw))
    wts ./= sum(wts)
    nl = sys.n_max + 1
    E = 0.0
    O = zeros(P)
    EO = zeros(P)
    OO = zeros(P, P)
    w = _PairTableWalker(
        zeros(Int, sys.M),
        zeros(sys.M, nl),
        zeros(Int, sys.n_shells),
        zeros(Int, nl * nl)
    )
    Ocol = zeros(P, 1)
    for (p, b) in zip(wts, basis)
        w.n .= b
        _refresh!(w, sys, T)
        e = first(local_energy(sys, u, T, w.n, w.F))
        _pt_features!(Ocol, 1, w, sys)
        o = Ocol[:, 1]
        E += p * e
        O .+= p .* o
        EO .+= (p * e) .* o
        OO .+= p .* (o * o')
    end
    return E, 2.0 .* (EO .- E .* O), OO .- O * O'
end

"""
    optimize_exact(sys::PairTableSystem; theta0 = zeros, tol = 1e-9, maxit = 2000) -> (theta, energy)

Minimize the variational energy of the pair-table Jastrow by exact enumeration: SR
steps with the exact metric and a backtracking step size. For small systems, where
it is the reference optimum the sampled optimization is judged against.
"""
function optimize_exact(
    sys::PairTableSystem;
    theta0=nothing,
    tol::Float64=1e-9,
    maxit::Int=2000
)
    P = pair_table_nparams(sys)
    θ = theta0 === nothing ? zeros(P) : copy(theta0)
    E, g, S = exact_vmc(sys, θ)
    α = 0.5
    for _ = 1:maxit
        λ = 1e-6 * max(tr(S) / P, 1e-12)
        dθ = -((S + λ * I) \ g)
        accepted = false
        for _ = 1:30
            θn = θ .+ α .* dθ
            En, gn, Sn = exact_vmc(sys, θn)
            if En <= E + 1e-14
                drop = E - En
                θ, E, g, S = θn, En, gn, Sn
                α = min(1.5α, 1.0)
                accepted = true
                drop < tol && return θ, E
                break
            end
            α *= 0.5
        end
        accepted || return θ, E
    end
    return θ, E
end
