# Shells

A Jastrow coefficient belongs to a *shell*, a class of site pairs that share one
parameter. `pair_shell[i, j]` is the shell of the ordered pair $(i, j)$, a symmetric
$M\times M$ integer matrix with entries $1, \dots, n_{\rm shells}$. The same table must
optimize a vector and evaluate it, so a caller that builds the table once and hands
it to both cannot have the two disagree.

## Displacement Shells

On a lattice with site positions, `GeneralLattice` keys a pair by its displacement:
all ordered pairs related by a lattice translation share one coefficient, and a
displacement and its reverse share a shell. Shells are not merged under rotations,
so on an anisotropic or multi-basis lattice two pairs at the same Euclidean distance
can sit in different shells, and an $8\times8$ torus has 34 of them. The shell count
is the length of the vector. On a 1D ring it reduces to the $\lfloor L/2\rfloor+1$
distances.

| Periodic Square | Sites $M$ | Shells | Shell Table |
|:---|:---|:---|:---|
| 8×8 | 64 | 34 | 0.03 MB |
| 16×16 | 256 | 130 | 0.5 MB |
| 32×32 | 1024 | 514 | 8.4 MB |
| 100×100 | 10 000 | 5002 | 800 MB |

## Coupling Shells

A graph has no displacement vectors. There `coupling_pair_shells(H; max_shells = 32)`
keys the shells by the couplings of the Hamiltonian, which it reads through
`pair_coupling(H, i, j)` and `hop_pairs(H)` (Moved from Pigsfli.jl, written by the
Pigsfli authors). The rule:

1. Shell 1 is on-site, for every site.
2. A pair that carries a coupling joins every other pair with the same couplings,
   compared to 10 significant digits. The couplings are what `pair_coupling` returns:
   $(V_{ij}, t_{ij})$ for the Bose-Hubbard family with a pair term, $(c_3, c_6)$ for
   the Rydberg chain. Coupled shells are ordered by decreasing summed magnitude.
3. An uncoupled pair (an all-zero tuple) is keyed by its graph distance over the hop
   pairs, so correlations beyond the couplings stay variational. Pairs the hops never
   connect share one shell.
4. When there are more coupled keys than `max_shells` leaves room for, consecutive
   keys in the strength order are merged into equal-count groups.

On a uniform chain with a $1/r^3$ table this puts the pairs at one distance into one
shell. The table depends only on the Hamiltonian and the lattice, so a cached vector
keeps its meaning.
