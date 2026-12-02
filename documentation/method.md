# The Method

Moved from the Pigsfli group wiki (page "PIGSFLI VMC", sections "Purpose and
Background" and "Derivations"), written by the Pigsfli authors.

## Why Variational Monte Carlo

A variational wavefunction $\psi$ with parameters $\theta$ is optimized by
minimizing its energy

```math
E = \frac{\langle\psi|H|\psi\rangle}{\langle\psi|\psi\rangle},
```

a sum over the whole Hilbert space. Inserting a resolution of the identity,

```math
E\,\langle\psi|\psi\rangle = \sum_n \langle\psi|n\rangle\langle n|H|\psi\rangle
 = \sum_n \frac{\langle n|H|\psi\rangle}{\langle n|\psi\rangle}\,\big|\langle n|\psi\rangle\big|^2 ,
```

so the energy is the average of the local energy
$E_L(n) = \langle n|H|\psi\rangle/\langle n|\psi\rangle$ over configurations drawn
from $p(n) = |\langle n|\psi\rangle|^2/\langle\psi|\psi\rangle$. A Metropolis walk
samples $p(n)$ without normalizing it, so the cost is set by the number of samples
needed to resolve $E$, not by the size of the space.

The configurations are occupation-number states $|n\rangle = |n_1,\dots,n_M\rangle$
of $N$ bosons on $M$ sites, at most $n_{\max}$ on a site.

## The Hamiltonians

The package's `System` is the Bose-Hubbard model,

```math
H = -\sum_{\langle i,j\rangle} t_{ij}\, b_i^\dagger b_j + \frac{U}{2}\sum_i n_i(n_i-1),
```

with $t_{ij}$ uniform or bond-resolved (`hop_amplitude`). Any other Hamiltonian
enters through the interface of [interfaces.md](interfaces.md), which asks only
that every off-diagonal term moves one particle between two sites. The extended
Bose-Hubbard model with a pair term $\sum_{i<j}V_{ij}n_in_j$, a Bose-Hubbard model
on a graph, and the three-level Rydberg chain of [pair_table.md](pair_table.md) all
have that property.

## The Gutzwiller State

A product of on-site factors with one parameter $\kappa$ that suppresses multiple
occupation. What the sampler evaluates is written in the occupation basis and so
carries the bosonic measure $1/\sqrt{n_i!}$:

```math
\psi_G(n) = \prod_i \frac{e^{-\kappa n_i^2/2}}{\sqrt{n_i!}} .
```

The form $\prod_i e^{-\kappa n_i(n_i-1)/2}$ differs from it by $e^{-\kappa N/2}$, a
constant at fixed $N$, and by the measure. Its variational content is the same.
On a hard-core model ($n_{\max}=1$) every configuration at fixed $N$ has the same
amplitude, so the Gutzwiller state is the constant state and the optimizer walks a
flat direction.

For a hop $i\to j$ the Metropolis ratio is

```math
\frac{p(n')}{p(n)} = \frac{n_i}{n_j+1}\; e^{-2\kappa\,[\,n_j - n_i + 1\,]} ,
```

where the prefactor is the ratio of the measures. `log_acceptance_ratio_gutzwiller`
computes it from the table $\log f(n) = -\kappa n^2/2 - \tfrac12\log n!$, which
already holds the measure. The local energy is

```math
E_L(n) = -\sum_{\langle i,j\rangle} t_{ij}\,\sqrt{n_i\,(n_j+1)}\;\frac{\psi_G(n')}{\psi_G(n)} + \frac{U}{2}\sum_i n_i(n_i-1),
```

with $\sqrt{n_i(n_j+1)}\,\psi_G(n')/\psi_G(n) = n_i\,e^{-\kappa(n_j-n_i+1)}$.

## The Jastrow State

A pair-correlated state with one coefficient per shell $s(i,j)$
(see [shells.md](shells.md)):

```math
\psi_J(n) = \frac{1}{\sqrt{\prod_i n_i!}}\exp\Big(-\tfrac{1}{2}\sum_{i, j} v_{s(i,j)}\, n_i n_j\Big),
```

with the sum over ordered pairs, $i=j$ included. Only differences of $v$ are
physical: the shells tile every ordered pair, so $\sum_s O_s = -N^2/2$ is constant
at fixed $N$, and adding a constant to every component leaves the normalized state
unchanged. Two optimizations of one system can print visibly different vectors
for the same state. Compare them shifted to a common component.

### The Hop Ratio

For a hop of one particle $s\to d$ write $h_i = \sum_k v_{s(i,k)}\,n_k$ for the field
the configuration exerts on site $i$. Expanding
$\sum_{ij} v_{ij}(n+\delta)_i(n+\delta)_j$ with $\delta = e_d - e_s$,

```math
\ln\frac{\psi_J(n')}{\psi_J(n)} = (h_s - h_d) - \tfrac12\big(v_{ss} + v_{dd}\big) + v_{sd} + \tfrac12\ln\frac{n_s}{n_d+1},
```

where the last term is the measure. Both on-site coefficients appear: on a cell
with inequivalent sublattices $v_{ss}\neq v_{dd}$. The Metropolis ratio is the
exponential squared. The `System` sampler sums it directly
(`compute_delta_logpsi_realspace`). The general sampler (`MC/hamiltonian_MC.jl`)
evaluates it in $O(1)$ from a stored field $h$, which an accepted move updates in
$O(M)$.

## The Local Energy of a General Hamiltonian

Let $H$ be real and symmetric in the occupation basis, and let every off-diagonal
term move one particle. Then $H|n\rangle$ overlaps only $|n\rangle$ itself and the
configurations $n^{s\to d}$ reached by moving one particle along a hop pair, so

```math
E_L(n) = \underbrace{\langle n|H|n\rangle}_{\texttt{diagonal\_energy}} \;+ \sum_{(s,d)\,\in\,\texttt{hop\_pairs}} \underbrace{\langle n^{s\to d}|H|n\rangle}_{\texttt{hop\_element}}\;\frac{\psi(n^{s\to d})}{\psi(n)} .
```

The symmetry of $H$ lets the element from $n$ to $n'$ stand for the one from $n'$
to $n$. Illegal hops (an empty source, a destination at the cap) return zero and
are skipped. The model enters only through the two methods; the ratio is the
wavefunction's.

The gradient needs the log-derivatives. For the Jastrow
$O_k(n) = \partial_{v_k}\ln\psi = -\tfrac12 P_k(n)$ with
$P_k = \sum_{(i,j)\in k} n_i n_j$ over ordered pairs. Each walker stores the integer
sums $P_k$ and the fields $h_i=\sum_j v_{s(i,j)} n_j$, and updates them on an accepted
move in $O(M)$, so a hop ratio costs $O(1)$. A measurement costs the local energy,
$O(|\mathcal P|)$, plus the metric's outer product, $O(K^2)$ for $K$ shells.

## The Proposal

The general sampler draws one ordered pair uniformly from the $|\mathcal P|$ hop
pairs. Each unordered bond appears once in each direction, so the forward and
reverse proposals both have probability $1/|\mathcal P|$, the proposal is symmetric
on any lattice, and the acceptance is $\min(1, |\psi(n')/\psi(n)|^2)$. An illegal
draw counts as a rejected attempt, which keeps detailed balance.

The `System` sampler draws a random site and then a random neighbour. Its forward
probability is $1/(M z_s)$ and its reverse $1/(M z_d)$, so it is not symmetric where
coordination numbers differ, as at an open boundary, and its acceptance carries no
correction. The size of the effect on an open-boundary optimization has not been
measured. It can change the optimized parameters only; the `System` sampler is kept
as it is so that the vectors it has produced stay reproducible.

## Error Bars

In the general samplers a block is `block_size` (default 200) consecutive steps of
ALL walkers, and the standard errors come from the scatter of the block means. A
block of one step per walker is correlated with the next through single-hop moves,
so its scatter understates the error. The defaults are 200 walkers, 30,000 steps
and 5,000 equilibration steps per measurement. The floating fields are re-derived
from the occupations once per block, so rounding in the incremental update cannot
accumulate.

A step moves one particle of each walker, so consecutive steps are nearly the same
configuration. The `HamiltonianSystem` sampler therefore measures each walker every
`measure_every` steps, by default a quarter sweep ($M/4$ steps for $M$ sites); the
blocks still count steps. On honeycomb tori of 32, 72 and 128 sites at $n=1$,
$U/t=11.5$ (an optimized vector, the default sizes, 8 seeds each) the seed-to-seed
error of the energy and of the gradient was the same at every stride from 1 to a
full sweep, while the time of a measurement fell 2-, 5.3- and 11-fold at the quarter
sweep. At 128 sites the reported error of the energy was about half its seed-to-seed
scatter (0.057 against 0.104) at every stride, so the blocks there are still
correlated; the stride does not cause it.

## Stochastic Reconfiguration

Every optimizer here is stochastic reconfiguration (SR). With
$O_k(n) = \partial_k \ln\psi(n)$ the step solves

```math
(S + \lambda_{\rm eff})\,\Delta\theta = \eta\, g, \qquad
S_{kl} = \langle O_k O_l\rangle - \langle O_k\rangle\langle O_l\rangle, \qquad
g_k = 2\big(\langle E_L O_k\rangle - \langle E_L\rangle\langle O_k\rangle\big),
```

and the parameters move to $\theta - \Delta\theta$. $S$ is the metric of the
manifold of states, so the step is the natural-gradient direction and does not
depend on how the state is parametrized. The shift is relative,
$\lambda_{\rm eff} = \lambda\,\mathrm{tr}(S)/\dim$: the scale of $S$ grows with size
and filling, and the relative form regularizes the exact null modes (the
normalization gauges above) by the same fraction everywhere. `optimize_SR` is the
plain form, for the Gutzwiller $\kappa$. The Jastrow vectors need the bounded
driver of [trust_region.md](trust_region.md).
