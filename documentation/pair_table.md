# The Pair-Table Jastrow

Moved from Pigsfli.jl (`src/trial_states/pair_table.jl` and `pair_table_vmc.jl`)
and from the Pigsfli group wiki, section "The Pair-Table Jastrow of the Rydberg
Chain". Written by the Pigsfli authors.

The pair-table Jastrow was built for the three-level Rydberg chain: an open chain
of $L$ atoms at filling $N=L$, with the levels up, flat and down at $n = 2, 1, 0$.
Its four moves (u0↔0u, d0↔0d, 00↔ud, 00↔du) each transfer one unit between two
coupled atoms, so it fits the Hamiltonian interface of
[interfaces.md](interfaces.md). The model (K. Mukherjee, H. Barghathi, A. Del Maestro
and R. Mukherjee, Phys. Rev. Lett. **137**, 150601 (2026)) lives in Pigsfli; this
package needs only its hop elements and diagonal energy. Energies are in MHz.

## The Ansatz

```math
\ln\psi(n) = -\tfrac12\sum_{i,j} v_{s(i,j)}\,n_i n_j - \tfrac12\sum_i \ln n_i! + \sum_i a_i\,n_i + \sum_{(i,j)\in\mathcal T} W(n_i, n_j) .
```

The three variational blocks are:

- the density Jastrow $v$, one entry per shell; on the chain the shells are the pair
  distances ([shells.md](shells.md), with the couplings $(c_3, c_6)$), $L$ shells
  with on-site;
- a fugacity $a_i$ per site;
- an $(n_{\max}+1)\times(n_{\max}+1)$ table $W$ over the levels of a table pair, left
  site's level first, on the ordered pairs $\mathcal T$ (`table_pairs`, $i<j$). On the
  chain these are the bonds $(i, i+1)$ (`chain_table_pairs`).

The parameter vector is $\theta = [v;\, a;\, \mathrm{vec}(W)]$, column-major:
`pair_table_nparams(n_shells, M, n_max)` $=$ shells $+$ sites $+ (n_{\max}+1)^2$, which
is $2L+9$ on the chain. `pair_table_split` returns the three blocks.

Each block answers a shortfall. A density Jastrow is bilinear in the occupations,
so on one pair it can express only $-v\,n_i n_j$, a rank-one function of the two
levels. The van der Waals pair energies form a full $3\times3$ table, and the move
amplitudes depend on the two levels in a way no bilinear form matches; $W$ gives
each level pair its own weight. The fugacity lets the density profile of the open
chain, and a boundary detuning, shape the state. A uniform $a_i$ is a constant at
fixed $N$.

The ansatz was chosen by exact enumeration, each candidate optimized exactly on the
full sector of the Rb chain at the default spacing. The table gives
$E_{\rm var}-E_0$ in MHz and, in brackets, the squared overlap with the ground state.

| Guide | Parameters | N = 6, Nearest | N = 8, Nearest | N = 8, Every Pair | N = 10, Nearest | N = 10, Every Pair |
|:---|:---|:---|:---|:---|:---|:---|
| Motzkin indicator | 0 | 64.5 (0.255) | 91.3 (0.143) | 93.1 (0.172) | 118.7 (0.080) | 119.7 (0.104) |
| Density Jastrow, distance shells | $N$ | 7.34 (0.912) | 8.42 (0.888) | 7.10 (0.923) | 9.33 (0.869) | 8.12 (0.907) |
| Plus a fugacity per atom | $2N$ | 3.92 (0.960) | 4.13 (0.960) | 2.93 (0.978) | 4.50 (0.959) | 3.28 (0.977) |
| Plus the nearest-neighbour table (this ansatz) | $2N+9$ | 0.62 (0.994) | 0.69 (0.992) | 0.38 (0.997) | 0.72 (0.992) | 0.43 (0.997) |
| A table at every distance | About $10N$ | 0.50 (0.995) | 0.59 (0.993) | 0.36 (0.997) | 0.63 (0.993) | 0.41 (0.997) |

The table $W$ removes 83–87 % of the gap left after the fugacities, and a table at
every distance adds little more. With a 200 MHz boundary detuning the ansatz is
0.40 MHz above $E_0$ at $N=8$, where the density Jastrow alone is 71 MHz above. A
fugacity on the two end atoms alone recovers less than half of what the per-atom
fugacity does.

## Fast Evaluation

All three blocks fold into a one-body table $u_i(c)$ and a pair table $T_{ij}(c,b)$
(`pair_table_tables`), so that

```math
\ln\psi(n) = \sum_i u_i(n_i) + \sum_{i<j} T_{ij}(n_i, n_j),
```

with $u_i(c) = -\tfrac12 v_{s(i,i)}c^2 - \tfrac12\ln c! + a_i c$, and
$T_{ij}(c,b) = -v_{s(i,j)}\,cb$ plus $W(c,b)$ on the table pairs (stored for both
orders of the pair). In code the tables are `u[c+1, i]` and `T[c+1, b+1, i, j]`, and
`pair_table_lnpsi(u, T, n)` sums them directly.

Each walker stores the fields $F_k(c) = \sum_{j\neq k} T_{kj}(c, n_j)$, the pair energy
site $k$ would have at level $c$ (`pair_table_fields!`). For $q$ units moving
$s\to d$, from levels $(a_s, a_d)$ to $(b_s, b_d)$ (`pair_table_log_hop`),

```math
\begin{aligned}
\ln\frac{\psi(n')}{\psi(n)} &= \big[u_s(b_s) - u_s(a_s)\big] + \big[u_d(b_d) - u_d(a_d)\big] \\
&\quad + \big[F_s(b_s) - F_s(a_s)\big] + \big[F_d(b_d) - F_d(a_d)\big] \\
&\quad + T_{sd}(b_s,b_d) - T_{sd}(b_s,a_d) - T_{sd}(a_s,b_d) + T_{sd}(a_s,a_d) .
\end{aligned}
```

The fields count the $s$–$d$ pair once from each end, each time with the other site
at its old level, and the last line corrects that. The ratio is $O(1)$, and an
accepted move updates the fields in $O((n_{\max}+1)M)$ (`pair_table_field_change!`).
Pigsfli's projector Monte Carlo evaluates the same state with the same helpers, so
the optimized and the evaluated amplitudes cannot drift apart.

## Log-Derivatives and Gauge Directions

```math
O_{v_k} = -\tfrac12\sum_{(i,j)\in k} n_i n_j, \qquad
O_{a_i} = n_i, \qquad
O_{W(c,b)} = \#\{\,(i,j)\in\mathcal T : (n_i, n_j) = (c,b)\,\}.
```

Three combinations are constant at fixed $N$ and are pure normalization:
$\sum_k O_{v_k} = -N^2/2$, $\sum_i O_{a_i} = N$ and $\sum_{c,b} O_{W(c,b)} = |\mathcal T|$.
Each is an exact null mode of the metric, regularized by the relative shift
$\lambda\,\mathrm{tr}(S)/\dim$. Compare two optimized vectors only up to these shifts.

## The Sampler and the Exact Optimum

`PairTableSystem(H, N, pair_shell, table_pairs)` holds what the sampler needs, and
`MC_integration(sys, PairTableJastrowWavefunction(θ); ...)` is the measurement: the
general fixed-$N$ Metropolis sampler of [method.md](method.md) with the pair-table
ratio. Each walker carries its fields, its shell sums and its level-pair counts,
updated on an accepted move. The local energy is evaluated only every
`measure_every` steps; the trust-region driver uses $\max(1,\lfloor M/2\rfloor)$. One
step moves each walker by one hop, so consecutive steps are strongly correlated,
and with every pair coupled the local energy sums $L(L-1)$ hops, so evaluating it
after every move would dominate the cost.

For small systems `exact_vmc(sys, θ)` gives the energy, gradient and metric by
enumeration of the fixed-$N$ basis, and `optimize_exact(sys)` minimizes the energy
with exact SR steps and a backtracking step size. They are the references the
sampled optimization is tested against: on the $N=6$ chain with every pair coupled,
the optimized vector recovers all but $10^{-3}$ of the drop from $\theta=0$ to the
exact optimum.
