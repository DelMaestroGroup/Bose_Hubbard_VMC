# pair_table.jl
#
# Moved from Pigsfli.jl (src/trial_states/pair_table.jl), written by the Pigsfli
# authors under the MIT licence. Pigsfli's projector Monte Carlo evaluates its
# pair-table guiding state with these same helpers, so the amplitude optimized here
# and the amplitude evaluated there cannot drift apart. The arithmetic is unchanged.
#
# ── The pair-table Jastrow ───────────────────────────────────────────────────
#
#     ln ψ(n) = −½ Σ_ij v[s(i,j)] n_i n_j − ½ Σ_i ln n_i!      the density Jastrow
#             + Σ_i a_i n_i                                     a per-site fugacity
#             + Σ_{(i,j) in table pairs} W[n_i+1, n_j+1]        a level-pair table
#
# with θ = [v; a; vec(W)]. A density Jastrow is bilinear in the occupations, so on a
# pair it can express only −v·n_i n_j; the table W gives the table pairs a free
# weight per level pair. See documentation/pair_table.md.
#
# Everything folds into a one-body table u[c+1, i] and a pair table
# T[c+1, b+1, i, j] (site i at level c, site j at level b, i ≠ j, symmetric under
# swapping the two (level, site) pairs), so that ln ψ = Σ_i u(n_i) + Σ_{i<j} T(n_i, n_j).
# The fields F[k, c+1] = Σ_{j≠k} T[c+1, n_j+1, k, j] make a hop ratio O(1).

"""
    PairTableJastrowWavefunction(theta)

The pair-table Jastrow with parameters `theta = [v; a; vec(W)]`: one `v` per shell,
one fugacity per site, and the `(n_max+1)²` entries of the level-pair table `W`,
column-major, left site's level first. The shells and table pairs belong to the
system ([`PairTableSystem`](@ref)).
"""
struct PairTableJastrowWavefunction{T<:Real} <: Wavefunction
    theta::Vector{T}
end

"""Number of parameters of the pair-table Jastrow on `M` sites with `n_shells` shells."""
pair_table_nparams(n_shells::Int, M::Int, n_max::Int=2) = n_shells + M + (n_max + 1)^2

"""
    pair_table_split(theta, n_shells, M, n_max = 2) -> (v, a, W)

The three blocks of a pair-table parameter vector.
"""
function pair_table_split(theta::AbstractVector{Float64}, n_shells::Int, M::Int, n_max::Int=2)
    nl = n_max + 1
    length(theta) == pair_table_nparams(n_shells, M, n_max) || throw(
        ArgumentError(
            "the pair-table Jastrow on $M sites with $n_shells shells has " *
            "$(pair_table_nparams(n_shells, M, n_max)) parameters, got $(length(theta))."
        )
    )
    v = theta[1:n_shells]
    a = theta[n_shells+1:n_shells+M]
    W = reshape(theta[n_shells+M+1:end], nl, nl)
    return v, a, W
end

"""
    pair_table_tables(theta, pair_shell, table_pairs, n_max = 2) -> (u, T)

The one-body table `u[c+1, i]` and the pair table `T[c+1, b+1, i, j]` of the
amplitude, so that ln ψ(n) = Σ_i u[n_i+1, i] + Σ_{i<j} T[n_i+1, n_j+1, i, j].
"""
function pair_table_tables(
    theta::AbstractVector{Float64},
    pair_shell::AbstractMatrix{Int},
    table_pairs::Vector{Tuple{Int,Int}},
    n_max::Int=2
)
    M = size(pair_shell, 1)
    K = shell_count(pair_shell)
    v, a, W = pair_table_split(theta, K, M, n_max)
    nl = n_max + 1
    u = zeros(nl, M)
    for i = 1:M, c = 0:n_max
        u[c+1, i] = -0.5 * v[pair_shell[i, i]] * c^2 - 0.5 * _lnfact(c) + a[i] * c
    end
    T = zeros(nl, nl, M, M)
    for i = 1:M, j = 1:M
        i == j && continue
        vij = v[pair_shell[i, j]]
        for c = 0:n_max, b = 0:n_max
            T[c+1, b+1, i, j] = -vij * c * b
        end
    end
    for (i, j) in table_pairs
        (1 <= i < j <= M) ||
            throw(ArgumentError("table pair ($i, $j) is not an ordered pair of sites 1..$M."))
        for c = 0:n_max, b = 0:n_max
            T[c+1, b+1, i, j] += W[c+1, b+1]
            T[b+1, c+1, j, i] += W[c+1, b+1]
        end
    end
    return u, T
end

"""The nearest-neighbour pairs (i, i+1) of an open chain of `M` sites, the table pairs of a chain."""
chain_table_pairs(M::Int) = [(i, i + 1) for i = 1:M-1]

"""
    pair_table_lnpsi(u, T, n) -> Float64

ln ψ(n) of the pair-table Jastrow with tables `(u, T)`, summed directly (the
reference for every ratio).
"""
function pair_table_lnpsi(u::AbstractMatrix{Float64}, T::Array{Float64,4}, n::AbstractVector{<:Integer})
    M = length(n)
    s = 0.0
    @inbounds for i = 1:M
        s += u[n[i]+1, i]
        for j = i+1:M
            s += T[n[i]+1, n[j]+1, i, j]
        end
    end
    return s
end

"""
    pair_table_log_hop(u, T, F, n, s, d, q) -> Float64

ln ψ(n')/ψ(n) for `q` units moving `s → d` (1-based sites), from the one-body table,
the pair table and the fields `F[k, c+1] = Σ_{j≠k} T[c+1, n_j+1, k, j]` of `n`. The
move must keep both sites in 0..n_max.
"""
@inline function pair_table_log_hop(u, T, F, n, s::Int, d::Int, q::Int)
    @inbounds begin
        as, ad = n[s], n[d]
        bs, bd = as - q, ad + q
        x = u[bs+1, s] - u[as+1, s] + u[bd+1, d] - u[ad+1, d]
        x += F[s, bs+1] - F[s, as+1] + F[d, bd+1] - F[d, ad+1]
        x += T[bs+1, bd+1, s, d] - T[bs+1, ad+1, s, d] - T[as+1, bd+1, s, d] + T[as+1, ad+1, s, d]
        return x
    end
end

"""
    pair_table_fields!(F, T, n, n_max) -> F

The fields `F[k, c+1]` of every site and level of the configuration `n`, summed afresh.
"""
function pair_table_fields!(
    F::AbstractMatrix{Float64},
    T::Array{Float64,4},
    n::AbstractVector{<:Integer},
    n_max::Int
)
    M = length(n)
    fill!(F, 0.0)
    @inbounds for k = 1:M, j = 1:M
        j == k && continue
        b = n[j] + 1
        for c = 0:n_max
            F[k, c+1] += T[c+1, b, k, j]
        end
    end
    return F
end

"""
    pair_table_field_change!(F, T, k, old, new, n_max) -> F

Move the fields for site `k` going from level `old` to `new`: every other site sees
its pair term with `k` change. O((n_max+1) M).
"""
@inline function pair_table_field_change!(
    F::AbstractMatrix{Float64},
    T::Array{Float64,4},
    k::Int,
    old::Int,
    new::Int,
    n_max::Int
)
    M = size(F, 1)
    @inbounds for j = 1:M
        j == k && continue
        for c = 0:n_max
            F[j, c+1] += T[c+1, new+1, j, k] - T[c+1, old+1, j, k]
        end
    end
    return F
end
