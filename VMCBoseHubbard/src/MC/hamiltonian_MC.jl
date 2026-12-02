# hamiltonian_MC.jl
#
# Moved from Pigsfli.jl (src/trial_states/native_vmc.jl, its "native" Jastrow VMC),
# written by the Pigsfli authors under the MIT licence. The arithmetic and the
# order of the random draws are unchanged, so vectors Pigsfli optimized with it
# reproduce bit for bit.
#
# ── The Jastrow sampler for a general Hamiltonian ────────────────────────────
#
# The amplitude is
#
#     ψ(n) = exp(-½ Σ_ij v[s(i,j)] n_i n_j) / √(∏_i n_i!),
#
# with the sum over ordered pairs, i = j included. A measurement returns, in a
# VMCResults,
#
#     mean_energy, sem_energy   ⟨E_L⟩ and its blocked standard error
#     gradient                  g_k = 2(⟨E_L O_k⟩ − ⟨E_L⟩⟨O_k⟩)
#     metric                    S_kl = ⟨O_k O_l⟩ − ⟨O_k⟩⟨O_l⟩
#     acceptance_ratio
#
# with O_k = ∂ ln ψ / ∂ v_k = −½ Σ_{(i,j) in shell k} n_i n_j and
# E_L(n) = E_diag(n) + Σ_{hops} ⟨n'|H|n⟩ ψ(n')/ψ(n).
#
# THE SAMPLER. Fixed-N Metropolis on |ψ|², one walker move = one hop drawn uniformly
# from the ordered hop pairs. Each unordered pair appears once in each direction, so
# the proposal is symmetric on any lattice. (A "random site, then a random neighbour"
# draw is not symmetric when coordination numbers differ, as on an open boundary.)
# Each walker carries h_i = Σ_j v[s(i,j)] n_j, the integer shell sums
# P_k = Σ_{(i,j) in k} n_i n_j, both updated on an accepted move (O(M)), so a hop
# ratio costs O(1). The local energy, O(number of hops), and the metric's outer
# product, O(n_shells²), are evaluated only when a walker is measured.
#
# THE STRIDE. A step moves one particle of each walker, so consecutive steps are
# almost the same configuration and measuring each of them buys little. A walker is
# measured every `measure_every` steps; the default is a quarter sweep, M ÷ 4 steps
# for M sites. On honeycomb tori of 32, 72 and 128 sites at n = 1, U/t = 11.5 (an
# optimized vector, 200 walkers, 30000 steps, 8 seeds each) it cut the time of a
# measurement 2-, 5.3- and 11-fold against measuring every step, at the same
# seed-to-seed error of the energy and the gradient. Measuring every step reproduces
# the earlier sampler's energies digit for digit, but costs more than it did: the
# local energy is now evaluated at each measurement rather than on each acceptance.
#
# THE ERROR BAR. Blocks are `block_size` consecutive steps of ALL walkers, whatever
# the stride. A block of one step per walker is correlated with the next one through
# single-hop moves and so understates the error.

# One walker: occupations, h_i = Σ_j v[s(i,j)] n_j, the integer shell sums P_k, and
# the local energy with its kinetic and diagonal parts.
mutable struct _HamiltonianWalker
    n::Vector{Int}
    h::Vector{Float64}
    P::Vector{Int}
    E::Float64
    T::Float64
    V::Float64
end

function _jastrow_fields!(h, v, ps, n)
    M = length(n)
    @inbounds for i = 1:M
        acc = 0.0
        for j = 1:M
            acc += v[ps[j, i]] * n[j]
        end
        h[i] = acc
    end
    return h
end

function _shell_sums!(P, ps, n)
    fill!(P, 0)
    M = length(n)
    @inbounds for i = 1:M
        n[i] == 0 && continue
        for j = 1:M
            P[ps[j, i]] += n[i] * n[j]
        end
    end
    return P
end

# ln ψ(n')/ψ(n) for one particle src → dst (1-based), both legal.
@inline function _jastrow_log_ratio(v, ps, n, h, s::Int, d::Int)
    @inbounds begin
        dJ = (h[s] - h[d]) - 0.5 * (v[ps[s, s]] + v[ps[d, d]]) + v[ps[s, d]]
        return dJ + 0.5 * log(n[s] / (n[d] + 1))
    end
end

"""
    local_energy(sys::HamiltonianSystem, v, n, h) -> (E_L, kinetic, diagonal)

The local energy of configuration `n` for the Jastrow vector `v`, given its fields
`h_i = Σ_j v[s(i,j)] n_j`.
"""
function local_energy(sys::HamiltonianSystem, v, n::Vector{Int}, h::Vector{Float64})
    ps = sys.pair_shell
    T = 0.0
    @inbounds for (s, d) in sys.hops
        (n[s] >= 1 && n[d] < sys.n_max) || continue
        el = hop_element(sys.ham, s, d, n)
        el == 0.0 && continue
        T += el * exp(_jastrow_log_ratio(v, ps, n, h, s, d))
    end
    V = diagonal_energy(sys.ham, n)
    return T + V, T, V
end

function _refresh!(w::_HamiltonianWalker, sys::HamiltonianSystem, v)
    _jastrow_fields!(w.h, v, sys.pair_shell, w.n)
    _shell_sums!(w.P, sys.pair_shell, w.n)
    w.E, w.T, w.V = local_energy(sys, v, w.n, w.h)
    return w
end

# A random configuration of N particles under the cap, one walker's start.
function _random_configuration(rng::AbstractRNG, M::Int, N::Int, n_max::Int)
    n = zeros(Int, M)
    for _ = 1:N
        while true
            i = rand(rng, 1:M)
            if n[i] < n_max
                n[i] += 1
                break
            end
        end
    end
    return n
end

# Apply the accepted hop s → d to the walker's sums, then to its occupations.
function _move!(w::_HamiltonianWalker, sys::HamiltonianSystem, v, s::Int, d::Int)
    ps = sys.pair_shell
    n = w.n
    M = length(n)
    @inbounds begin
        for j = 1:M
            nj = n[j]
            nj == 0 && continue
            w.P[ps[d, j]] += 2 * nj
            w.P[ps[s, j]] -= 2 * nj
        end
        w.P[ps[d, d]] += 1
        w.P[ps[s, s]] += 1
        w.P[ps[s, d]] -= 2
        for j = 1:M
            w.h[j] += v[ps[j, d]] - v[ps[j, s]]
        end
        n[s] -= 1
        n[d] += 1
    end
    return w
end

# Sample standard deviation.
function _sample_std(x)
    m = sum(x) / length(x)
    return sqrt(sum(abs2, x .- m) / (length(x) - 1))
end

"""
    MC_integration(sys::HamiltonianSystem, wf::JastrowWavefunction; num_walkers = 200,
                   num_MC_steps = 30000, num_equil_steps = 5000, block_size = 200,
                   measure_every = max(1, M ÷ 4), rng = default_rng()) -> VMCResults

One VMC measurement of the Jastrow vector `wf.vr` on `sys`. A step moves one particle
of every walker. Each walker is measured every `measure_every` steps after the
equilibration (M is the number of sites). `block_size` counts STEPS of all walkers,
measured or not; the error bars come from the scatter of the block means. No density
correlation is measured (those fields are empty).
"""
function MC_integration(
    sys::HamiltonianSystem,
    wf::JastrowWavefunction;
    num_walkers::Int=200,
    num_MC_steps::Int=30000,
    num_equil_steps::Int=5000,
    block_size::Int=200,
    measure_every::Union{Int,Nothing}=nothing,
    rng::AbstractRNG=Random.default_rng()
)
    v = wf.vr
    K = sys.n_shells
    length(v) == K ||
        error("MC_integration: the Jastrow vector has $(length(v)) entries, the shell table $K.")
    M = size(sys.pair_shell, 1)
    stride = measure_every === nothing ? max(1, M ÷ 4) : measure_every
    stride >= 1 || throw(ArgumentError("MC_integration: measure_every must be at least 1, got $stride."))
    walkers = [
        _refresh!(
            _HamiltonianWalker(
                _random_configuration(rng, M, sys.N, sys.n_max),
                zeros(M),
                zeros(Int, K),
                0.0,
                0.0,
                0.0
            ),
            sys,
            v
        ) for _ = 1:num_walkers
    ]
    hops = sys.hops
    nh = length(hops)
    ps = sys.pair_shell

    # Block accumulators, and the block means kept for the error bars.
    bE = 0.0
    bT = 0.0
    bV = 0.0
    bO = zeros(K)
    bEO = zeros(K)
    bOO = zeros(K, K)
    blocks_E = Float64[]
    blocks_T = Float64[]
    blocks_V = Float64[]
    blocks_O = Vector{Vector{Float64}}()
    blocks_EO = Vector{Vector{Float64}}()
    tO = zeros(K)
    tEO = zeros(K)
    tOO = zeros(K, K)
    tE = 0.0
    tT = 0.0
    tV = 0.0
    nsamp = 0
    in_block = 0
    measured_in_block = 0
    accepted = 0
    attempted = 0
    O = zeros(K)

    for step = 1:num_MC_steps
        for w in walkers
            n = w.n
            attempted += 1
            nh == 0 && continue
            s, d = @inbounds hops[rand(rng, 1:nh)]
            if n[s] >= 1 && n[d] < sys.n_max
                lr = 2.0 * _jastrow_log_ratio(v, ps, n, w.h, s, d)
                if lr >= 0.0 || rand(rng) < exp(lr)
                    _move!(w, sys, v, s, d)
                    accepted += 1
                end
            end
        end
        step <= num_equil_steps && continue
        in_block += 1
        if (step - num_equil_steps) % stride == 0
            measured_in_block += 1
            for w in walkers
                w.E, w.T, w.V = local_energy(sys, v, w.n, w.h)
                E = w.E
                isfinite(E) || continue
                @inbounds for k = 1:K
                    O[k] = -0.5 * w.P[k]
                end
                bE += E
                bT += w.T
                bV += w.V
                @inbounds for k = 1:K
                    bO[k] += O[k]
                    bEO[k] += E * O[k]
                    for l = 1:K
                        bOO[l, k] += O[l] * O[k]
                    end
                end
            end
        end
        in_block == block_size || continue
        # A block closes every `block_size` steps; one that held no measurement (a
        # stride longer than the block) adds nothing.
        if measured_in_block > 0
            c = measured_in_block * num_walkers
            push!(blocks_E, bE / c)
            push!(blocks_T, bT / c)
            push!(blocks_V, bV / c)
            push!(blocks_O, bO ./ c)
            push!(blocks_EO, bEO ./ c)
            tE += bE
            tT += bT
            tV += bV
            tO .+= bO
            tEO .+= bEO
            tOO .+= bOO
            nsamp += c
            bE = bT = bV = 0.0
            fill!(bO, 0.0)
            fill!(bEO, 0.0)
            fill!(bOO, 0.0)
        end
        in_block = 0
        measured_in_block = 0
        # Re-derive the floating sums from the occupations once per block, so
        # rounding in the incremental h cannot accumulate over a long run.
        for w in walkers
            _jastrow_fields!(w.h, v, ps, w.n)
        end
    end

    acceptance = attempted > 0 ? accepted / attempted : 0.0
    nb = length(blocks_E)
    if nb == 0
        return VMCResults(
            Inf, Inf, Inf, Inf, Inf, Inf, Float64[], Float64[],
            fill(NaN, K), fill(Inf, K), fill(NaN, K, K),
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
    seg = nb > 1 ? [_sample_std(getindex.(gb, k)) / sqrt(nb) for k = 1:K] : fill(Inf, K)
    return VMCResults(
        Em, sem(blocks_E),
        tT / nsamp, sem(blocks_T),
        tV / nsamp, sem(blocks_V),
        Float64[], Float64[],
        g, seg, S,
        nsamp, acceptance, blocks_E, attempted - accepted
    )
end

# The trust-region driver's measurement of a general system.
vmc_measure(sys::HamiltonianSystem, v, n_max::Int; kw...) =
    MC_integration(sys, JastrowWavefunction(v); kw...)
