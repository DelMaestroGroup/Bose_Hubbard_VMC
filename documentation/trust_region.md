# The Trust-Region Driver

Moved from Pigsfli.jl with the code (`src/optimizer/trust_region.jl`, whose comment
blocks carry the same traces), and from the Pigsfli group wiki, sections
"Optimization: Stochastic Reconfiguration", "The Adaptive Step" and "The Adaptive
Step: Measured". Written by the Pigsfli authors.

`optimize_trust_region(sys, v0, n_max; ...)` runs one bounded SR optimization from
`v0`. `run_trust_region(sys_at, n_params, U, n_max, seed; ...)` wraps it with the
seeding, the restarts and the U ladder, and is what a caller normally uses. Both
measure through `vmc_measure(sys, params, n_max; ...)`, so any system with a
measurement method can be optimized (see [interfaces.md](interfaces.md)).

## Why Plain SR Is Not Enough

The Gutzwiller $\kappa$ is a single clamped parameter, and `optimize_SR` handles it
well. A Jastrow vector is different. The SR gradient is linear in $U$ while the
metric is not, so a step length tuned in the superfluid overshoots by the factor $U$
on the Mott side, and the overshoot reinforces itself. Measured on a $3\times3$
periodic square at unit filling and $U/t = 40$, iteration by iteration:

| Iteration | What Happened |
|:---|:---|
| 1 | Cold start $v=0$, $E=+123.5$, $\lVert g\rVert=315$. At $U/t=4$ the same metric gave $\lVert g\rVert = 31.5$, so a rate that steps about 0.3 there steps about 3.1 here, past the optimum |
| 2 | The sampler freezes: acceptance falls from 0.49 to 0.003. Every hop out of the Mott configuration creates a doublon the over-repulsive Jastrow rejects |
| 3 | A frozen sampler reports zero variance. $\mathrm{tr}(S)\to0$ takes the relative shift down with it ($1.1\times10^{-1}\to1.1\times10^{-4}$), so the next step is amplified. The energy error $\to0$ makes the stop test on the predicted drop unreachable, and $\mathrm{SE}(g)\to0$ makes every gradient component read as resolved |
| 5 | The local kinetic energy carries $e^{\Delta\ln\psi}$, so the runaway $v$ overflows it: $E=-6.5\times10^7$, $\lVert g\rVert=1.2\times10^9$, a step of $4.8\times10^6$ |
| 6 on | Every walker is pinned at unit filling: $E\equiv0$, $g\equiv0$, acceptance 0 |

The optimizer then either runs out its budget or, since $g\equiv0$ reads as
"gradient statistically zero", certifies convergence and returns a vector with
entries of order $10^6$. Its overshoot guard lowers $\eta$ for the next step but
keeps the parameters the bad step produced, and once the walkers are frozen there
is no signal to walk back with.

An ablation at $U/t=40$ shows which change fixes it. Each result is scored by the
exact variational energy of the returned vector, against
$E^\ast = -1.83239$, the exact optimum of the same 5-parameter ansatz found by
Nelder-Mead on the 24,310-state Fock basis.

| Optimizer | Exact Energy of the Result |
|:---|:---|
| Plain SR, cold start | $+360.0$ ($v\sim10^{12}$) |
| Plain SR with a continuation in $U$ | $+360.0$ ($v\sim6$) |
| Trust region and step rejection, cold start | $-1.83229$ (gap $1.1\times10^{-4}$) |
| Trust region, step rejection and the ladder | $-1.83223$ (gap $1.6\times10^{-4}$) |

The trust region is the fix. A continuation alone is not one: warm-starting a step
rule that cannot bound itself only moves where it explodes.

## The Driver

1. **Trust region.** Each step is scaled so that its Fubini-Study length
   $\sqrt{\Delta v^{\sf T} S\,\Delta v}$, the distance moved in state space, is at most
   `fs_step` (0.10), and so that $\lVert\Delta v\rVert_\infty$ is at most `max_dv`
   (0.5). Both are needed. The Fubini-Study length is the physical measure and is
   blind to the normalization gauge, but it is computed from the metric, so it reads
   near zero exactly when a collapsing metric inflates the step. The max-norm cap is
   the metric-free backstop.
2. **Rejection.** The driver re-measures after every step and undoes it if the
   energy rose grossly (by more than `z_energy` combined standard errors and more
   than 1 % of $|E|$) or the sampler came back unusable: a non-finite energy, or a
   standard error of exactly zero, the frozen-walker signature (`vmc_usable`). It
   then halves $\eta$ and retries from the parameters that were still good. Eight
   consecutive rejections end the run.
3. **Best-iterate return.** The lowest-energy vector measured is returned, not the
   last one, so a late bad step cannot leave the caller holding garbage.
4. **Three stop tests**, any of which must hold for `patience` consecutive
   iterations: the SR-predicted drop at the reference $\eta = 0.05$ is below
   `z_energy` standard errors; the Fubini-Study step has collapsed below 5 % of the
   cap ("the state has stopped moving", which matters deep in the Mott phase where
   a nearly frozen sampler understates the error the first test uses); or the energy
   has not improved by a resolvable amount in `stall_patience` iterations. Since the
   best iterate is returned, "no longer improving" is exactly when the remaining
   budget buys nothing.
5. **Continuing, not restarting.** A run that ends its budget still improving is
   continued from its best vector, twice at most. The trust region caps the distance
   one step moves, so the iterations needed grow with the distance to travel: a
   $6\times6$ square at $U/t=16.7$ starts at $E\approx+145$ and spends about 40 steps
   getting down.
6. **The U ladder**, only for a start that cannot be sampled at all. It re-approaches
   $U$ from $U_0 = 4$ in factors of two (`trust_region_U_ladder`), each rung from
   the previous rung's answer.

`run_trust_region` seeds the default random-number generator from its `seed`
argument and restores the caller's stream afterwards. Seeding from a hash of the
system's parameters makes the optimization a function of the system.

## The Adaptive Step

With a fixed $\eta$ and Fubini-Study cap, the Rydberg pair-table Jastrow alternates
between two energies. At $N=8$ and 16 (nearest neighbours) every step ran into the
cap, and from about iteration 15 the energy alternated between values about 1 MHz
apart ($-206.0$ and $-206.9$ MHz at $N=8$; $-423.3$ and $-425.7$ at $N=16$). The
best-iterate return hid it, but the run spent its budget bouncing.

**Why a fixed rate fails.** Near a minimum, $E \approx E^\ast + \tfrac12\delta^{\sf T}H\delta$.
In coordinates whitened by $S$, the SR update multiplies each eigencomponent of the
error by $1-\eta h$, with $h$ the curvatures of $E$ in the metric. The step is stable
only while $\eta h < 2$. A curvature carries the energy unit, so $\eta$ is not
dimensionless. On the Bose-Hubbard family $h$ is of order $t$ to $U$, which is why
$\eta=0.05$ works there (and why the large-$U$ trouble above is "the gradient is
linear in $U$"). On the $N=8$ Rydberg chain the curvatures at the optimum run from
30 to 360 MHz, so $\eta h$ reaches 18, nine times past the bound, and the cap is the
only thing holding the step.

**The rule** (keyword `adaptive_trust`):

1. **Rate from the measured curvature.** An accepted step $\Delta v$ (with
   $v_{\rm new} = v_{\rm old} - \Delta v$) joins two gradients, and
   $g_{\rm old} - g_{\rm new} \approx H\Delta v$. The secant (Barzilai-Borwein)
   quotient $q = \Delta v^{\sf T}(g_{\rm old}-g_{\rm new})/\Delta v^{\sf T}(S+\lambda)\Delta v$
   estimates the curvature along the step. The driver keeps the largest seen,
   $h_{\rm est} = \max(q, 0.95\,h_{\rm est})$, and sets $\eta = 1/h_{\rm est}$ clamped to
   $[\eta_0/256, \eta_0]$. Plain Barzilai-Borwein takes $1/q$ from the last step,
   which steps a soft direction and then blows up a stiff one; on $N=16$ that gave an
   energy spike about every 6 iterations.
2. **A moving radius.** The Fubini-Study cap starts at `fs_step` and never exceeds
   it. A step whose energy rose by a resolved amount cuts it to a quarter (floor
   `fs_step`/16), and so does a rejected step. Every other accepted step grows it by
   1.5×.
3. **Heavy-ball momentum.** The step adds 0.7 of the previous accepted step and is
   re-capped. With $\eta=1/h_{\max}$ a soft direction contracts only by
   $1-h/h_{\max}$ per step, and $h_{\max}/h_{\min}=12$ at $N=8$; without momentum the
   $N=16$ chain ended 0.2 MHz short of the fixed-cap answer. The momentum is dropped
   on a resolved rise, and whenever the previous step points uphill at the new point
   ($g\cdot\Delta v_{\rm prev}\le0$, the gradient restart of O'Donoghue and Candès).
4. **Resolved curvature only.** $q$ updates $h_{\rm est}$ only when
   $\Delta v^{\sf T}(g_{\rm old}-g_{\rm new})$ exceeds twice its noise from the gradient
   standard errors. Otherwise a small step reads noise as a large curvature, cuts
   $\eta$, and the run stalls in ever smaller steps.
5. **A longer stop test.** The stop test must hold for twice `patience`
   consecutive iterations, since the small late steps each gain less than the
   energy resolution. The tests read the step at the reference $\eta=0.05$ and the
   full cap, so neither a small $\eta$ nor a shrunk radius can make them fire early.

The default is `adaptive_trust_default(sys)`: off for the Bose-Hubbard `System`, so
its optimizations and the vectors cached from them are unchanged, and on for every
other system.

### Measured

A sweep of 30 systems, with its pass rule fixed in advance, covered the soft-core
$3\times3$ square at $U/t = 0.5$–100 at low and high filling and $n_{\max}=2$,
hard-core rings with $V$ up to $8t$ and $V_2$, a $1/r^3$ graph, the $6\times6$ square at
$U/t=16.7$, and the Rydberg chain at $N = 8, 16, 30$ with both ranges and
$\delta = 0$ and 200 MHz.

- No 2-cycle appeared anywhere; the fixed rule cycled in 7 of the 12 Rydberg cases.
- Every enumerable case ended within $2\times10^{-4}$ of the exact optimum of its
  ansatz, in units of the drop from $v=0$.
- At $N=16$ and 30 the adaptive step reached a lower energy than the fixed rule in
  all eight cases, by 0.02 to 1.3 MHz (long independent VMC of each vector).
- The Bose-Hubbard cases took 0–8 more iterations than the fixed rule.

The Rydberg cases follow. Iterations include restarts. "Cycles" counts sign changes
of successive energy changes larger than 0.2 % of $|E|$. For $N=8$ the energy is the
exact $E_{\rm var}-E_0$; for $N=16$ and 30 it is a long VMC estimate (errors
0.01–0.14 MHz).

| N | Range | δ (MHz) | Fixed: Iterations | Fixed: Cycles | Fixed: Energy (MHz) | Adaptive: Iterations | Adaptive: Cycles | Adaptive: Energy (MHz) |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| 8 | 1 | 0 | 30 | 13 | +0.689 | 18 | 0 | +0.688 |
| 8 | All | 0 | 16 | 0 | +0.705 | 18 | 0 | +0.380 |
| 8 | 1 | 200 | 39 | 12 | +0.417 | 27 | 0 | +0.407 |
| 8 | All | 200 | 21 | 3 | +0.671 | 23 | 0 | +0.378 |
| 16 | 1 | 0 | 71 | 22 | −425.80 | 41 | 0 | −425.82 |
| 16 | All | 0 | 47 | 29 | −504.95 | 35 | 0 | −505.08 |
| 16 | 1 | 200 | 49 | 4 | −405.91 | 52 | 0 | −407.07 |
| 16 | All | 200 | 40 | 4 | −481.60 | 46 | 0 | −482.57 |
| 30 | 1 | 0 | 36 | 0 | −806.93 | 44 | 0 | −807.83 |
| 30 | All | 0 | 43 | 0 | −970.59 | 54 | 0 | −971.88 |
| 30 | 1 | 200 | 31 | 0 | −786.21 | 47 | 0 | −787.54 |
| 30 | All | 200 | 45 | 0 | −946.89 | 45 | 0 | −948.00 |

On one core the Rydberg optimization takes about 7–10 s at $N=8$, 20–50 s at
$N=16$ and 30–100 s at $N=30$, the upper end with every pair coupled.

## Reading a Large-U Optimization

- **Low acceptance is physical.** The Mott state's only fluctuations are virtual
  doublon-holon pairs of amplitude $\sim t/U$, so a single-hop walker accepts about
  1 % of proposals at $U/t=40$.
- **The reported energy is optimistic.** A nearly frozen chain understates its own
  variance, so the error bar does not cover the gap: at $U/t=40$ on the $3\times3$
  square the Monte Carlo energy reads $-1.85$ against an exact $-1.83$ for the same
  vector. This is why the driver also stops on the Fubini-Study collapse.
- **Vectors differ by a constant.** Two optimizations of one system can print
  visibly different vectors for the same normalized state; see the gauge directions
  in [method.md](method.md) and [pair_table.md](pair_table.md).
- **A warm start from a smaller $U$** is cheap insurance on the Mott side, even
  though the trust region is what makes the optimization safe.

## Cost

A walker moves one hop per step, and the metric grows as the square of the
parameter count. With the `HamiltonianSystem` sampler and its quarter-sweep
measurement stride, a cold optimization of the $8\times8$ honeycomb torus (128 sites,
132 shells) at $n=1$, $U/t=11.5$ took 90 iterations and under 3 minutes on one
laptop core. Measuring every step, the same optimization took 27 minutes. The number
of iterations grows with the lattice, because the trust region caps the distance one
step moves the state and a cold start is farther from the optimum on a larger
lattice. A start from the $6\times6$ vector, matched by displacement, took 13. A shell table merged under the lattice's point group would cut the parameter
count; it has not been tried.
