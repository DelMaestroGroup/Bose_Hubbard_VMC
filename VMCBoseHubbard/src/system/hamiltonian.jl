# hamiltonian.jl
#
# Moved from Pigsfli.jl (src/trial_states/native_vmc.jl and the model hooks of
# src/models/model_interface.jl), written by the Pigsfli authors under the MIT
# licence. Pigsfli's four model hooks appear here under package names.
#
# ── The Hamiltonian interface ────────────────────────────────────────────────
#
# The general samplers (MC/hamiltonian_MC.jl, MC/pair_table_MC.jl) read a
# Hamiltonian only through these methods, so any model whose off-diagonal terms each
# move one particle between two sites can be optimized without this package knowing
# it: the extended Bose-Hubbard model with a pair term, a graph, the three-level
# Rydberg chain. Sites are 1-based and `n` is an occupation vector.
#
#     n_sites(H)               the number of sites M
#     hop_pairs(H)             the ordered pairs (s, d) that carry a hop, each once
#     hop_element(H, s, d, n)  the signed ⟨n'|H|n⟩ of one particle moving s → d,
#                              0.0 for an empty source, a full destination or no term
#     diagonal_energy(H, n)    the whole diagonal energy of n
#     max_occupation(H)        the largest occupation of a site
#     pair_coupling(H, i, j)   optional: the couplings joining i and j, for
#                              coupling_pair_shells; () by default
#
# H must be real and symmetric in the occupation basis. The names are not exported,
# so a caller with functions of its own under these names extends them qualified,
# `VMCBoseHubbard.hop_element(H::MyHamiltonian, s, d, n) = ...`.

"""
    AbstractHamiltonian

Supertype of a Hamiltonian read through the interface of `system/hamiltonian.jl`:
`n_sites`, `hop_pairs`, `hop_element`, `diagonal_energy`, `max_occupation` and,
optionally, `pair_coupling`.
"""
abstract type AbstractHamiltonian end

"""`n_sites(H)`: the number of sites."""
function n_sites end
"""`hop_pairs(H)`: the ordered pairs `(s, d)` (1-based) that carry an off-diagonal term, each once."""
function hop_pairs end
"""`hop_element(H, s, d, n)`: the signed `⟨n'|H|n⟩` of moving one particle `s → d` out of `n`; `0.0` when there is no such move."""
function hop_element end
"""`diagonal_energy(H, n)`: the whole diagonal energy of the configuration `n`."""
function diagonal_energy end
"""`max_occupation(H)`: the largest occupation of a site."""
function max_occupation end
"""`pair_coupling(H, i, j)`: the couplings joining sites `i` and `j`, for [`coupling_pair_shells`](@ref). The default `()` leaves every pair uncoupled."""
pair_coupling(::AbstractHamiltonian, i, j) = ()

# The samplers tabulate log n! for n <= 100. No wavefunction needs more on one site:
# the weight of n > 100 at any physical coupling is zero to machine precision.
const VMC_N_MAX_CAP = 100

"""`shell_count(pair_shell)`: the number of shells of a shell table, 0 for an empty one."""
shell_count(pair_shell::AbstractMatrix{Int}) = size(pair_shell, 1) == 0 ? 0 : maximum(pair_shell)

"""
    HamiltonianSystem(H, N, pair_shell; n_max = min(N, max_occupation(H), 100), hops = hop_pairs(H))

What the general Jastrow sampler needs to know about a system: the Hamiltonian, the
particle number `N`, the occupation cap `n_max`, the shell table `pair_shell`
(M×M, symmetric, shells 1..n_shells) and the ordered hop pairs.
"""
struct HamiltonianSystem{H<:AbstractHamiltonian}
    ham::H
    N::Int
    n_max::Int
    pair_shell::Matrix{Int}
    n_shells::Int
    hops::Vector{Tuple{Int,Int}}
end

function HamiltonianSystem(
    H::AbstractHamiltonian,
    N::Int,
    pair_shell::AbstractMatrix{Int};
    n_max::Int=min(N, max_occupation(H), VMC_N_MAX_CAP),
    hops::Vector{Tuple{Int,Int}}=hop_pairs(H)
)
    M = size(pair_shell, 1)
    size(pair_shell) == (M, M) || throw(ArgumentError("pair_shell must be square."))
    pair_shell == permutedims(pair_shell) || throw(ArgumentError("pair_shell must be symmetric."))
    N <= M * n_max ||
        throw(ArgumentError("cannot place N = $N particles on $M sites with cap $n_max."))
    isempty(hops) && N > 0 && throw(ArgumentError("the Hamiltonian has no hop pairs on this lattice."))
    return HamiltonianSystem(H, N, n_max, Matrix{Int}(pair_shell), shell_count(pair_shell), hops)
end

# ── The package's own model behind the interface ─────────────────────────────

"""
    BoseHubbardHamiltonian(t, U, lattice; n_max = typemax(Int))

The Bose-Hubbard model of [`System`](@ref) behind the Hamiltonian interface, so the
general sampler and the exact references can serve it: hopping `t` (a scalar or a
per-bond matrix, read through [`hop_amplitude`](@ref)) on the bonds of `lattice`,
`U/2 n(n−1)` on site, occupations capped at `n_max`.
"""
struct BoseHubbardHamiltonian{Tt} <: AbstractHamiltonian
    t::Tt
    U::Float64
    lattice::AbstractLattice
    n_max::Int
end
BoseHubbardHamiltonian(t, U::Real, lattice::AbstractLattice; n_max::Int=typemax(Int)) =
    BoseHubbardHamiltonian(t, Float64(U), lattice, n_max)

n_sites(H::BoseHubbardHamiltonian) = length(H.lattice.neighbors)
max_occupation(H::BoseHubbardHamiltonian) = H.n_max
function hop_pairs(H::BoseHubbardHamiltonian)
    seen = Set{Tuple{Int,Int}}()
    pairs = Tuple{Int,Int}[]
    for i in 1:n_sites(H), j in H.lattice.neighbors[i]
        j == i && continue
        hop_amplitude(H.t, i, j) == 0 && continue
        for p in ((i, j), (j, i))
            p in seen || (push!(seen, p); push!(pairs, p))
        end
    end
    return pairs
end
@inline function hop_element(H::BoseHubbardHamiltonian, s::Int, d::Int, n::AbstractVector{Int})
    @inbounds (n[s] >= 1 && n[d] < H.n_max) || return 0.0
    return -hop_amplitude(H.t, s, d) * sqrt(n[s] * (n[d] + 1))
end
function diagonal_energy(H::BoseHubbardHamiltonian, n::AbstractVector{Int})
    e = 0.0
    for x in n
        e += 0.5 * H.U * x * (x - 1)
    end
    return e
end
pair_coupling(H::BoseHubbardHamiltonian, i::Int, j::Int) =
    (0.0, j in H.lattice.neighbors[i] ? Float64(hop_amplitude(H.t, i, j)) : 0.0)
