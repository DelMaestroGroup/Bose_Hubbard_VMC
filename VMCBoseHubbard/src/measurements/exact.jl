# exact.jl
#
# Moved from Pigsfli.jl (src/trial_states/native_vmc.jl and pair_table_vmc.jl),
# written by the Pigsfli authors under the MIT licence.
#
# ── Exact enumeration: the references the samplers are tested against ───────

# ln n!, summed; the form the Jastrow and pair-table amplitudes use.
function _lnfact(n::Int)
    s = 0.0
    for k = 2:n
        s += log(k)
    end
    return s
end

"""
    jastrow_lnpsi(v, pair_shell, n) -> Float64

`ln ψ(n)` of the Jastrow vector `v`, `−½ (Σ_ij v[s(i,j)] n_i n_j + Σ_i ln n_i!)`,
summed directly.
"""
function jastrow_lnpsi(
    v::AbstractVector{Float64},
    pair_shell::AbstractMatrix{Int},
    n::AbstractVector{Int}
)
    M = length(n)
    s = 0.0
    @inbounds for i = 1:M
        n[i] == 0 && continue
        for j = 1:M
            s += v[pair_shell[i, j]] * n[i] * n[j]
        end
        s += _lnfact(n[i])
    end
    return -0.5 * s
end

"""
    fock_basis(M, N, n_max) -> Vector{Vector{Int}}

Every occupation vector of `N` particles on `M` sites with at most `n_max` on a site.
"""
function fock_basis(M::Int, N::Int, n_max::Int)
    out = Vector{Int}[]
    cfg = zeros(Int, M)
    function rec(site, left)
        if site == M
            left <= n_max && (cfg[M] = left; push!(out, copy(cfg)))
            return
        end
        for k = 0:min(left, n_max)
            cfg[site] = k
            rec(site + 1, left - k)
        end
    end
    M == 0 ? out : (rec(1, N); out)
end

"""
    exact_hamiltonian(sys) -> (basis, H)

The Hamiltonian of a [`HamiltonianSystem`](@ref) or [`PairTableSystem`](@ref) on its
fixed-N basis, built from `hop_element` and `diagonal_energy` alone (dense; for small
systems). Its spectrum is the check that a Hamiltonian implements the interface
correctly.
"""
function exact_hamiltonian(sys)
    M = n_sites(sys.ham)
    basis = fock_basis(M, sys.N, sys.n_max)
    index = Dict(b => k for (k, b) in enumerate(basis))
    H = zeros(length(basis), length(basis))
    for (k, b) in enumerate(basis)
        H[k, k] = diagonal_energy(sys.ham, b)
        for (s, d) in sys.hops
            (b[s] >= 1 && b[d] < sys.n_max) || continue
            el = hop_element(sys.ham, s, d, b)
            el == 0.0 && continue
            c = copy(b)
            c[s] -= 1
            c[d] += 1
            H[index[c], k] += el
        end
    end
    return basis, H
end

"""
    exact_vmc(sys::HamiltonianSystem, v) -> (energy, gradient, metric)

`⟨ψ|H|ψ⟩/⟨ψ|ψ⟩`, its gradient and the SR metric of the Jastrow vector `v`, by exact
enumeration of the basis, with the sampler's local energy.
"""
function exact_vmc(sys::HamiltonianSystem, v::AbstractVector{Float64})
    M = size(sys.pair_shell, 1)
    K = sys.n_shells
    basis = fock_basis(M, sys.N, sys.n_max)
    lw = [2 * jastrow_lnpsi(v, sys.pair_shell, b) for b in basis]
    w = exp.(lw .- maximum(lw))
    w ./= sum(w)
    E = 0.0
    O = zeros(K)
    EO = zeros(K)
    OO = zeros(K, K)
    P = zeros(Int, K)
    h = zeros(M)
    for (p, b) in zip(w, basis)
        _jastrow_fields!(h, v, sys.pair_shell, b)
        _shell_sums!(P, sys.pair_shell, b)
        e = first(local_energy(sys, v, b, h))
        o = -0.5 .* P
        E += p * e
        O .+= p .* o
        EO .+= (p * e) .* o
        OO .+= p .* (o * o')
    end
    return E, 2.0 .* (EO .- E .* O), OO .- O * O'
end
