# coupling_shells.jl
#
# Moved from Pigsfli.jl (src/trial_states/native_vmc.jl), written by the Pigsfli
# authors under the MIT licence.

"""
    coupling_pair_shells(H::AbstractHamiltonian; max_shells = 32) -> Matrix{Int}

A Jastrow shell table for a lattice with no displacement vectors (a graph, or any
lattice whose couplings come from a pair-interaction table). The rule:

1. Shell 1 is on-site, for every site.
2. A pair that carries a coupling joins the shell of every other pair with the same
   couplings, `pair_coupling(H, i, j)` compared to 10 significant digits. For the
   Bose-Hubbard family that is `(V_ij, t_ij)`, so on a uniform chain with a 1/r³
   table the pairs at one distance share a shell. The coupled shells are ordered by
   decreasing sum of the couplings' magnitudes.
3. An uncoupled pair is keyed by its graph distance over the hop pairs, so
   correlations beyond the couplings are still variational. Pairs the hops never
   connect share one shell.
4. When there are more distinct coupled keys than `max_shells` leaves room for,
   consecutive keys in the strength order are merged into equal-count groups.

A table built this way is symmetric and depends only on the Hamiltonian and the
lattice, so a cached vector keeps its meaning.
"""
function coupling_pair_shells(H::AbstractHamiltonian; max_shells::Int=32)
    M = n_sites(H)
    hops = hop_pairs(H)
    # Graph distances over the hop bonds.
    nbrs = [Int[] for _ = 1:M]
    for (s, d) in hops
        push!(nbrs[s], d)
    end
    dist = fill(typemax(Int), M, M)
    for a = 1:M
        dist[a, a] = 0
        q = [a]
        while !isempty(q)
            x = popfirst!(q)
            for y in nbrs[x]
                if dist[a, y] == typemax(Int)
                    dist[a, y] = dist[a, x] + 1
                    push!(q, y)
                end
            end
        end
    end
    r10(x) = x == 0.0 ? 0.0 : round(Float64(x); sigdigits=10)
    coupled = Dict{Vector{Float64},Vector{Tuple{Int,Int}}}()
    far = Dict{Int,Vector{Tuple{Int,Int}}}()
    for i = 1:M, j = i+1:M
        key = Float64[r10(x) for x in pair_coupling(H, i, j)]
        if any(!=(0.0), key)
            push!(get!(coupled, key, Tuple{Int,Int}[]), (i, j))
        else
            push!(get!(far, dist[i, j], Tuple{Int,Int}[]), (i, j))
        end
    end
    ckeys = sort(collect(keys(coupled)); by=k -> (-sum(abs, k), k))
    fkeys = sort(collect(keys(far)))
    room = max(max_shells - 1 - length(fkeys), 1)
    group =
        length(ckeys) <= room ? collect(1:length(ckeys)) :
        [fld((r - 1) * room, length(ckeys)) + 1 for r = 1:length(ckeys)]
    ps = ones(Int, M, M)
    nc = isempty(group) ? 0 : maximum(group)
    for (r, k) in enumerate(ckeys), (i, j) in coupled[k]
        ps[i, j] = ps[j, i] = 1 + group[r]
    end
    for (r, k) in enumerate(fkeys), (i, j) in far[k]
        ps[i, j] = ps[j, i] = 1 + nc + r
    end
    return ps
end
