# Interfaces

The package optimizes a wavefunction for a Hamiltonian it does not need to know.
Three extension points make that possible; the Bose-Hubbard `System` keeps its own
sampler and works as before.

## The Hamiltonian Interface

A subtype of `AbstractHamiltonian` implements, with 1-based sites and an occupation
vector `n`:

| Method | Returns |
|:---|:---|
| `n_sites(H)` | The number of sites $M$ |
| `hop_pairs(H)` | The ordered pairs `(s, d)` that carry an off-diagonal term, each once |
| `hop_element(H, s, d, n)` | The signed element $\langle n'\vert H\vert n\rangle$ of moving one particle `s → d` out of `n`; `0.0` for an empty source, a full destination or no such term |
| `diagonal_energy(H, n)` | The whole diagonal energy of `n` |
| `max_occupation(H)` | The largest occupation of a site |
| `pair_coupling(H, i, j)` | Optional: a tuple of the couplings joining `i` and `j`, for [coupling shells](shells.md); default `()` |

The interface assumes $H$ is real and symmetric and that every off-diagonal term
moves one particle (see [method.md](method.md)). These names are not exported, so a
caller with functions of its own under the same names (Pigsfli has
`diagonal_energy` and `max_occupation` for its models) adds methods as
`VMCBoseHubbard.hop_element(H::MyHamiltonian, s, d, n) = ...`.

`BoseHubbardHamiltonian(t, U, lattice)` implements it for the package's own model,
so the general sampler and the exact references can be checked against the
`System` path.

A `HamiltonianSystem(H, N, pair_shell; n_max, hops)` adds the particle number, the
shell table and the occupation cap (`min(N, max_occupation(H), 100)` by default),
and `PairTableSystem(H, N, pair_shell, table_pairs; n_max, hops)` the table pairs of
the [pair-table Jastrow](pair_table.md). `MC_integration(sys, wf; rng, ...)` is the
measurement on either, and returns a `VMCResults`. For small systems the exact
references are `fock_basis(M, N, n_max)`, `exact_hamiltonian(sys)` (whose spectrum
checks an implementation of the interface), `exact_vmc(sys, params)` and, for the
pair table, `optimize_exact(sys)`.

## `vmc_measure`

The trust-region driver makes one external call,

```julia
vmc_measure(sys, params, n_max; num_walkers, num_MC_steps, num_equil_steps, block_size)
```

whose result must carry `mean_energy`, `sem_energy`, `gradient`,
`gradient_standard_error`, `metric` and `acceptance_ratio`. The package defines it
for `System` (the Jastrow vector, with the `System` sampler), `HamiltonianSystem`
and `PairTableSystem`. A new system or ansatz plugs into
`optimize_trust_region` and `run_trust_region` by adding a method.
`adaptive_trust_default(sys)` decides whether the adaptive step is on by default:
off for `System`, on otherwise.

## The Progress Callback

`optimize_SR`, `optimize_trust_region` and `run_trust_region` take a `callback`
keyword. It is called with a NamedTuple whose `kind` is one of

| `kind` | Fields |
|:---|:---|
| `:start` | `name` |
| `:iteration` | `iter`, `energy`, `sem`, `fs_step`, `acceptance`, `label` |
| `:rejection` | `iter`, `energy`, `energy_new`, `eta`, `usable`, `label` |
| `:note` | `message` |
| `:summary` | `name`, `converged`, `energy`, `iterations`, `rejects`, `acceptance`, `reason`, `param_name`, `params` |

`VMCConsoleReporter()` prints the events as a table, one line per iteration.
`callback = nothing` is silent. No decision and no random draw depends on the
callback. `optimize_SR` also takes `verbose` (its own block printing, on by default)
and `progress` (the progress bar of `MC_integration`, on by default), and returns
`(wavefunction, history, converged)` with the acceptance in each history entry;
`wf, history = optimize_SR(...)` still works.

## Reproducibility

`run_trust_region` seeds the default random-number generator from its `seed` and
restores the caller's stream afterwards; every draw of the samplers comes from that
generator unless an `rng` is passed. A seed computed from the system (Pigsfli hashes
a tuple of the system's parameters) makes the optimization a function of the system,
so every run of one system gets the same vector. Julia's `hash` of a tuple is stable
across processes on one Julia version but not promised across versions; a cache of
optimized vectors should record the Julia version it was made with.

VMC is stochastic at roughly the 0.1 % level, so a parameter is not meaningful to
more digits than that, and small differences between optimizations of different
systems, or across a code change, are not evidence of anything. The moves of code
into this package kept the arithmetic and the order of the random draws: re-priming
each of Pigsfli's 68 cached trial states from the same input gives the same bits
before and after the move.
