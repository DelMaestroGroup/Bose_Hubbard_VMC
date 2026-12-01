# trust_region.jl
#
# Moved from Pigsfli.jl (src/trial_states/jastrow.jl, where it optimized every
# Jastrow guiding state); written by the Pigsfli authors under the MIT licence.
# The arithmetic and the order of the random draws are unchanged from there, so a
# vector Pigsfli cached before the move is reproduced bit for bit.
#
# ── A trust-region stochastic-reconfiguration driver ─────────────────────────
#=
Optimize a parameter vector (a Jastrow vector, one coefficient per shell, or any
other ansatz with a measurement method) by stochastic reconfiguration, with every
step bounded.

WHY THIS IS NOT A CALL TO optimize_SR
─────────────────────────────────────
That optimizer diverges on the Mott side of the phase diagram, which is exactly
where a U sweep needs it. Measured on a 3×3 periodic square at unit filling and
U/t = 40 (traced iteration by iteration):

  it1  cold start v = 0, E = +123.5, ‖g‖ = 315.  The SR gradient is LINEAR in U —
       ‖g‖ was 31.5 at U/t = 4 on the identical metric — so a learning rate that
       steps ~0.3 at U/t = 4 steps ~3.1 here, straight past the optimum.
  it2  the sampler FREEZES: acceptance 0.49 → 0.003. Every hop out of the Mott
       configuration now creates a doublon the (over-repulsive) Jastrow rejects.
  it3  a frozen sampler reports ZERO variance. That inverts every safeguard at
       once: tr(S) → 0 takes the RELATIVE regularizer λ_eff = λ·tr(S)/dim down
       with it (1.1e-1 → 1.1e-4), so the next step is amplified rather than
       damped; the energy SEM → 0 makes the `predicted_drop ≤ z·SEM` stop test
       unreachable; and SE(g) → 0 makes every gradient component read as
       infinitely well resolved, so the `gradient_zero` stop is unreachable too.
  it5  the local kinetic energy carries exp(Δlogψ), so the runaway v overflows it:
       E = −6.5e7, ‖g‖ = 1.2e9, and the step is 4.8e6.
  it6+ every walker is pinned at unit filling: E ≡ 0, g ≡ 0, acceptance 0.

The optimizer either runs out its iteration budget or — since g ≡ 0 reads as
"gradient statistically zero" — certifies CONVERGENCE and returns a vector with
elements of order 1e6. Its own overshoot guard cannot help: it lowers η for the
NEXT step but keeps the parameters the bad step produced, and once the walkers
are frozen there is no signal left to walk back with.

Three changes fix it, and an ablation at U/t = 40 says which ones matter. Scored
by the EXACT variational energy ⟨ψ|H|ψ⟩ of the returned vector (no MC error in
the score), against E* = −1.83239, the exact optimum of this same 5-parameter
ansatz found by Nelder–Mead on the 24310-state Fock basis:

  stock optimize_SR, cold start ............  E = +360.0   (v ~ 1e12)
  stock optimize_SR + U-continuation .......  E = +360.0   (v ~ 6)
  trust region + step rejection, cold ......  E = −1.83229 (gap 1.1e-4)
  trust region + step rejection + ladder ...  E = −1.83223 (gap 1.6e-4)

so the trust region is the fix and continuation alone is NOT one — warm-starting
a step rule that cannot bound itself just moves where it explodes.

  1. TRUST REGION. Scale each SR step so the Fubini–Study length √(Δvᵀ S Δv) —
     the distance actually moved in state space — is at most `fs_step`, AND so
     ‖Δv‖∞ is at most `max_dv`. Both are needed: the FS length is the physical
     measure and is gauge-blind (S annihilates the fixed-N normalization gauge),
     but it is computed FROM the metric, so it reads ~0 exactly when a collapsing
     metric is inflating the step. The raw ‖Δv‖∞ cap is the metric-free backstop
     that catches that case.
  2. REJECTION. Re-measure after every step and UNDO it if the energy rose
     grossly or the sampler came back unusable (non-finite energy, or an SEM of
     exactly zero — the frozen-walker signature); halve η and retry from the
     parameters that were still good.
  3. BEST-ITERATE RETURN. Return the lowest-energy vector ever measured, not the
     last one, so a late bad step cannot leave the caller holding garbage.

A run that ends without settling is handled by CONTINUING from the vector it
found, not by restarting: the trust region caps how far one step moves the state,
so the iterations needed grow with the distance to travel, and a big lattice
simply needs more of them (a 6×6 at U/t = 16.7 starts at E ≈ +145 and spends ~40
steps getting down). The U-continuation ladder is kept for one narrow case only —
a starting point that cannot be sampled at all — since the ablation above shows a
ladder is not what fixes the large-U divergence.

Low acceptance at large U/t is physical, not a failure: the Mott state's only
fluctuations are virtual doublon–holon pairs of amplitude ~t/U, so a single-hop
Metropolis walker genuinely accepts ~1% of the time at U/t = 40. It does mean
the reported MC energy is optimistic there (−1.85 against the exact −1.83 for
the same vector, with an error bar far too small to cover it), which is why the
stop test is backed by a gauge-invariant "the state has stopped moving" test on
the FS step rather than trusting the energy resolution alone.
=#

# One SR step's trust region, in the two measures that bound each other's blind
# spot. fs_step is dimensionless (a state-space distance) and so transfers across
# systems; max_dv is in Jastrow units, where O(1) already means a large change in
# the guiding amplitudes.
const TRUST_REGION_FS_STEP = 0.10
const TRUST_REGION_MAX_DV = 0.50
# Consecutive rejections after which the step size has been halved past any use
# (0.05·2⁻⁸ ≈ 2e-4) and the run is declared stuck rather than ground down.
const TRUST_REGION_MAX_REJECTS = 8

"""
    vmc_usable(r) -> Bool

Whether a measurement can be stepped from. A frozen sampler returns identical
blocks, hence an SEM of exactly zero — the state that makes λ_eff, the energy
resolution and the gradient SNR all read as "keep going" while the walkers have
in fact stopped moving.
"""
vmc_usable(r) =
    isfinite(r.mean_energy) &&
    isfinite(r.sem_energy) &&
    r.sem_energy > 0 &&
    all(isfinite, r.gradient) &&
    all(isfinite, r.metric)

"""
    vmc_measure(sys, params, n_max; num_walkers, num_MC_steps, num_equil_steps, block_size) -> measurement

The one measurement the trust-region driver makes: a VMC run of the parameter
vector `params` on `sys`. The result must carry `mean_energy`, `sem_energy`,
`gradient`, `gradient_standard_error`, `metric` and `acceptance_ratio` (a
[`VMCResults`](@ref) does). A new system or ansatz plugs into the driver by adding a
method; the package defines them for the Bose-Hubbard [`System`](@ref) with a
Jastrow vector, and for the samplers of `MC/`.
"""
function vmc_measure end

vmc_measure(sys::System, v, n_max::Int; kw...) =
    MC_integration(sys, JastrowWavefunction(v), n_max; progress=false, kw...)

# ── Adaptive step: curvature-scaled η, a moving radius, momentum ──────────────
#=
A fixed η and Fubini–Study cap 2-cycle on the Rydberg pair-table Jastrow. At N = 8
and 16 (nearest neighbours) every step ran into the cap of 0.1, and from iteration
~15 the energy alternated between two values about 1 MHz apart (−206.0 / −206.9 at
N = 8; −423.3 / −425.7 at N = 16). The best-iterate return hid it, but the run spent
its whole budget, and at N = 16 two restarts, bouncing.

The cause is that η is not dimensionless. The SR step η S⁻¹g is stable only while
η·h < 2 for every curvature h of the energy in the metric S, and h carries the
energy unit. On the N = 8 Rydberg chain (by enumeration, at the optimum) the
curvatures run from 30 to 360 MHz, so η = 0.05 is 9× past the stability bound, and
the cap is the only thing holding the step. On the Bose–Hubbard family h is O(t)
to O(U), which is why η = 0.05 works there and why the large-U trouble documented
above is "the gradient is linear in U".

The adaptive rule:

  1. η FROM THE MEASURED CURVATURE. Every accepted step Δv gives a Rayleigh quotient
     of the Hessian along it from the two gradients it joins,
         q = Δvᵀ(g_old − g_new) / Δvᵀ(S + λ)Δv,
     a secant (Barzilai–Borwein) estimate. h_est keeps the largest seen, decaying
     by 0.95 per step so a stale value can fade, and η = 1/h_est, clamped to
     [η₀/256, η₀]. Taking the LARGEST curvature, not the last one, matters: plain BB
     steps take 1/q along a soft direction and then blow up the stiff one (measured
     on the N = 16 chain: an energy spike every ~6 iterations).
  2. A MOVING RADIUS. The FS cap starts at `fs_step` and never exceeds it. A step whose
     energy rose by a resolved amount cuts it to a quarter (floor fs_step/16), and
     any other accepted step grows it by 1.5×. A rejected step cuts it too.
  3. HEAVY-BALL MOMENTUM. The step adds β = 0.7 of the previous accepted step, then
     is re-capped. With η = 1/h_max the soft directions contract only by 1 − h/h_max
     per step (κ = h_max/h_min = 12 at N = 8), and with the sampling noise that left
     the N = 16 chain 0.2 MHz short of the fixed-cap answer. The momentum is dropped
     on a resolved rise and whenever the previous step points uphill at the new
     point (g·Δv_prev ≤ 0, the gradient restart of O'Donoghue and Candès), which
     stops it carrying a full-cap descent past the minimum.
  4. ONLY A RESOLVED CURVATURE COUNTS. q updates h_est only when Δvᵀ(g_old − g_new)
     exceeds twice its noise from the gradient standard errors. Otherwise small steps
     read noise as a large curvature, cut η, and the run stalls in ever smaller steps.
  5. The stop test must hold for twice `patience` consecutive iterations, since the
     small late steps each gain less than the energy resolution.

The stop tests read the step at the reference η = 0.05 and the FULL cap, so neither a
small curvature-set η nor a shrunk radius can make them fire early.

Measured over a pre-registered sweep of 30 systems (soft-core 3×3 at U/t = 0.5–100,
low and high filling, n_max = 2, hard-core rings with V up to 8t and V2, a 1/r³
graph, the 6×6 at U/t = 16.7, and the Rydberg chain at N = 8, 16, 30, both ranges,
δ = 0 and 200 MHz): no 2-cycle anywhere (the fixed rule bounced in 7 of the 12
Rydberg cases), every enumerable case within 2·10⁻⁴ of the exact optimum of its
ansatz in units of the drop from v = 0, and at N = 16 and 30 a lower energy than the
fixed rule in all eight cases, by 0.02 to 1.3 MHz (long independent VMC of each
vector). The Bose–Hubbard cases take 0–8 more iterations than the fixed rule.

The rule is OFF by default for the Bose-Hubbard `System`, so its optimizations and
every vector cached from them stay bit-identical to the fixed rule; it is on by
default for every other system.
=#
const TRUST_REGION_MOMENTUM = 0.7

"""
    adaptive_trust_default(sys) -> Bool

Whether [`optimize_trust_region`](@ref) uses the adaptive step on `sys` unless told
otherwise: off for the Bose-Hubbard [`System`](@ref), on for everything else.
"""
adaptive_trust_default(::System) = false
adaptive_trust_default(_) = true

"""
    optimize_trust_region(sys, v0, n_max; kwargs...) -> NamedTuple

Trust-region SR from `v0`, measuring with [`vmc_measure`](@ref). Returns
`(params, energy, converged, iterations, rejects, acceptance)`: the lowest-energy
vector measured, its energy, whether a stop test held, the iterations used, the
steps rejected and the last acceptance ratio. With `adaptive_trust` η follows the
measured curvature, the Fubini–Study cap shrinks on an energy rise, and the step
carries heavy-ball momentum (see the note above [`adaptive_trust_default`](@ref)).

Keywords: `eta` (0.05), `lambda` (relative shift, 2e-2), `fs_step`, `max_dv`,
`z_energy` (2.0), `max_iters` (60), `min_iters` (3), `patience` (2),
`stall_patience` (8), `max_rejects`, the four sampling sizes passed to
`vmc_measure`, `adaptive_trust`, `label` (a prefix for the reported lines) and
`callback` (see `optimizer/reporting.jl`).

The draws come from the default random-number generator; seed it, or use
[`run_trust_region`](@ref), which does.
"""
function optimize_trust_region(
    sys,
    v0::Vector{Float64},
    n_max::Int;
    eta::Float64=0.05,
    lambda::Float64=2e-2,
    fs_step::Float64=TRUST_REGION_FS_STEP,
    max_dv::Float64=TRUST_REGION_MAX_DV,
    z_energy::Float64=2.0,
    max_iters::Int=60,
    min_iters::Int=3,
    patience::Int=2,
    stall_patience::Int=8,
    max_rejects::Int=TRUST_REGION_MAX_REJECTS,
    num_walkers::Int=200,
    num_MC_steps::Int=30000,
    num_equil_steps::Int=5000,
    block_size::Int=200,
    adaptive_trust::Bool=adaptive_trust_default(sys),
    label::AbstractString="",
    callback=nothing
)
    measure(v) = vmc_measure(
        sys,
        v,
        n_max;
        num_walkers=num_walkers,
        num_MC_steps=num_MC_steps,
        num_equil_steps=num_equil_steps,
        block_size=block_size
    )

    v = copy(v0)
    r = measure(v)
    if !vmc_usable(r)
        @warn "$(label)VMC could not sample the starting vector (acceptance $(round(r.acceptance_ratio, digits=5))); returning it unchanged."
        return (
            params=copy(v0),
            energy=Inf,
            converged=false,
            iterations=0,
            rejects=0,
            acceptance=r.acceptance_ratio
        )
    end

    v_best, E_best = copy(v), r.mean_energy
    # `stuck` counts CONSECUTIVE rejections — the thing that means the optimizer
    # has nowhere left to go. `rejects` is cumulative and only gets reported: a
    # long run that rejects a step now and then is working, not failing.
    hits = 0
    rejects = 0
    stuck = 0
    since_best = 0
    iter = 0
    # The adaptive step (see adaptive_trust_default). Without it fs_cap is fs_step
    # throughout and the step rule is the fixed one.
    fs_cap = fs_step
    fs_floor = fs_step / 16
    eta0 = eta
    h_est = 0.0               # the largest Hessian curvature measured along a step
    mom = Float64[]           # the previous accepted step, for the momentum term

    while iter < max_iters
        iter += 1
        g, S, E, err = r.gradient, r.metric, r.mean_energy, r.sem_energy

        # Natural-gradient direction. The relative shift keeps one λ working
        # across sizes and fillings and regularizes the exact null mode every
        # canonical Jastrow has (Σ_shells O = −N²/2 is constant at fixed N, so a
        # uniform shift of v is a zero-curvature normalization gauge).
        lambda_eff = max(lambda * tr(S) / length(g), 1e-10)
        direction = (S + lambda_eff * I) \ g
        dv = eta .* direction

        # ── trust region ─────────────────────────────────────────────────────
        fs = sqrt(max(dot(dv, S * dv), 0.0))
        scale = 1.0
        fs > fs_step && (scale = min(scale, fs_step / fs))
        dv_inf = maximum(abs, dv)
        dv_inf > max_dv && (scale = min(scale, max_dv / dv_inf))

        # Energy drop the step is predicted to buy, at a FIXED reference η, so the
        # stop test does not tighten just because η was cut.
        predicted_drop = scale * 0.05 * dot(g, direction)
        if adaptive_trust && fs * scale > fs_cap
            scale = fs_cap / fs
        end
        dv .*= scale
        # Gradient restart: once the last step points uphill at the new point
        # (g·Δv_prev ≤ 0, the step being v − Δv), carrying it on would overshoot.
        adaptive_trust && !isempty(mom) && dot(g, mom) <= 0 && (mom = Float64[])
        if adaptive_trust && !isempty(mom)
            dv .+= TRUST_REGION_MOMENTUM .* mom
            fs = sqrt(max(dot(dv, S * dv), 0.0))
            scale = 1.0
            fs > fs_cap && (scale = fs_cap / fs)
            dv_inf = maximum(abs, dv)
            dv_inf > max_dv && (scale = min(scale, max_dv / dv_inf))
            dv .*= scale
        end
        fs_taken = fs * scale
        # The FS-collapse stop test reads the step the REFERENCE η would take under
        # the full caps, so an η or a radius cut by the adaptive rule cannot read as
        # "the state has stopped moving". Without adaptation it is the step taken.
        # The predicted drop is read at the same reference step.
        fs_stop = fs_taken
        if adaptive_trust
            fs_ref = 0.05 * sqrt(max(dot(direction, S * direction), 0.0))
            dref_inf = 0.05 * maximum(abs, direction)
            scale_ref = min(
                1.0,
                fs_ref > 0 ? fs_step / fs_ref : 1.0,
                dref_inf > 0 ? max_dv / dref_inf : 1.0
            )
            fs_stop = fs_ref * scale_ref
            predicted_drop = scale_ref * 0.05 * dot(g, direction)
        end

        r_new = measure(v .- dv)
        usable = vmc_usable(r_new)
        ascent = usable ? r_new.mean_energy - E : Inf
        # Reject only a GROSS ascent: both statistically resolved and a sizeable
        # fraction of the energy scale, so ordinary flat-region MC wiggles do not
        # throw away good steps.
        if !usable ||
           (ascent > z_energy * sqrt(err^2 + r_new.sem_energy^2) && ascent > 0.01 * abs(E))
            rejects += 1
            stuck += 1
            eta = max(0.5 * eta, 1e-4)
            if adaptive_trust
                fs_cap = max(0.25 * fs_cap, fs_floor)
                mom = Float64[]
            end
            _report(
                callback,
                (
                    kind=:rejection,
                    iter=iter,
                    energy=E,
                    energy_new=usable ? r_new.mean_energy : NaN,
                    eta=eta,
                    usable=usable,
                    label=label
                )
            )
            stuck >= max_rejects && break
            continue
        end

        if adaptive_trust
            if ascent > z_energy * sqrt(err^2 + r_new.sem_energy^2)
                fs_cap = max(0.25 * fs_cap, fs_floor)
                mom = Float64[]
            else
                fs_cap = min(1.5 * fs_cap, fs_step)
                mom = copy(dv)
            end
            # θ_new = θ_old − Δv, so g_old − g_new ≈ H Δv.
            # Only a RESOLVED curvature updates the estimate: the noise of y grows
            # relative to Δv as the steps shrink, and an unresolved q would read as a
            # large curvature, cut η and shrink the next step further.
            sy = dot(dv, g .- r_new.gradient)
            sy_err = sqrt(
                sum(
                    abs2.(dv) .*
                    (abs2.(r.gradient_standard_error) .+ abs2.(r_new.gradient_standard_error))
                )
            )
            if sy > z_energy * sy_err
                h_est = max(sy / (dot(dv, S * dv) + lambda_eff * dot(dv, dv)), 0.95 * h_est)
                eta = clamp(1 / h_est, eta0 / 256, eta0)
            end
        end

        v .-= dv
        r = r_new
        stuck = 0
        if r.mean_energy < E_best - z_energy * r.sem_energy
            since_best = 0
        else
            since_best += 1
        end
        if r.mean_energy < E_best
            E_best = r.mean_energy
            v_best = copy(v)
        end
        _report(
            callback,
            (
                kind=:iteration,
                iter=iter,
                energy=r.mean_energy,
                sem=r.sem_energy,
                fs_step=fs_taken,
                acceptance=r.acceptance_ratio,
                label=label
            )
        )

        # Three ways to be done, any of which is a real answer:
        #   * the SR-predicted drop is below the energy resolution — the classic
        #     scale-free test, and the one that fires on small lattices;
        #   * the Fubini–Study step has collapsed — gauge-invariant "the state has
        #     stopped moving", which matters deep in the Mott phase where a nearly
        #     frozen sampler understates the SEM the first test is measured against;
        #   * the energy has not improved by a resolvable amount in `stall_patience`
        #     iterations. Without this a 20-shell lattice grinds out the whole
        #     iteration budget and then the fallback ladder on top of it, for a
        #     vector that stopped changing long before — and since the driver
        #     returns the BEST iterate, "no longer improving" is exactly the
        #     condition under which the remaining budget buys nothing.
        settled =
            predicted_drop <= z_energy * err ||
            fs_stop <= 0.05 * fs_step ||
            since_best >= stall_patience
        hits = (iter >= min_iters && settled) ? hits + 1 : 0
        # The adaptive step descends in many small steps whose individual gains sit
        # below the energy resolution, so it must look settled for twice as long.
        hits >= (adaptive_trust ? 2 * patience : patience) && return (
            params=v_best,
            energy=E_best,
            converged=true,
            iterations=iter,
            rejects=rejects,
            acceptance=r.acceptance_ratio
        )

        eta *= 0.998
    end

    return (
        params=v_best,
        energy=E_best,
        converged=false,
        iterations=iter,
        rejects=rejects,
        acceptance=r.acceptance_ratio
    )
end

"""
    trust_region_U_ladder(U; U0 = 4.0, ratio = 2.0) -> Vector{Float64}

Continuation rungs from a well-sampled `U0` up to `U`, used only as a fallback.
Each rung is optimized from the previous rung's answer, so no single optimization
starts far from its own minimum.
"""
function trust_region_U_ladder(U::Float64; U0::Float64=4.0, ratio::Float64=2.0)
    U <= U0 && return [U]
    rungs = Float64[]
    u = U
    while u > U0 * ratio
        u /= ratio
        pushfirst!(rungs, u)
    end
    pushfirst!(rungs, U0)
    push!(rungs, U)
    return rungs
end

"""
    run_trust_region(sys_at, n_params, U, n_max, seed; v_init = nothing, callback = nothing,
                     name = "Jastrow", param_name = "v", kwargs...) -> NamedTuple

The whole optimization of one system: [`optimize_trust_region`](@ref) from
`v_init` (zeros if `nothing`), continued from the best vector while it runs out its
budget still improving (twice at most), and re-approached along the U ladder of
[`trust_region_U_ladder`](@ref) only when the start could not be sampled at all.

`sys_at(U)` builds the system to measure at on-site coupling `U`; only the ladder
asks for another `U`. `seed` seeds the default random-number generator for the
duration (`nothing` leaves it alone), and the caller's stream is restored
afterwards. Returns `(params, energy, converged, iterations, rejects, acceptance)`.
Other keywords go to `optimize_trust_region`.

Seeding from a value that identifies the system (a hash of its parameters) makes
the optimization reproducible: the same call returns the same vector.
"""
function run_trust_region(
    sys_at,
    n_params::Int,
    U,
    n_max::Int,
    seed;
    v_init::Union{Nothing,Vector{Float64}}=nothing,
    callback=nothing,
    name::AbstractString="Jastrow",
    param_name::AbstractString="v",
    kwargs...
)
    sys = sys_at(U)
    v0 = v_init === nothing ? zeros(n_params) : copy(v_init)
    length(v0) == n_params || error(
        "run_trust_region: v_init has $(length(v0)) entries, but the ansatz has $(n_params) parameters."
    )

    # The caller's stream is restored afterwards: nothing here should silently
    # reposition the default one.
    rng_state = copy(Random.default_rng())
    seed === nothing || Random.seed!(seed)

    _report(callback, (kind=:start, name=name))

    local v, E, converged, iters, rejects, acceptance
    try
        res = optimize_trust_region(sys, v0, n_max; callback=callback, kwargs...)
        v, E, converged, iters, rejects, acceptance = res.params,
        res.energy,
        res.converged,
        res.iterations,
        res.rejects,
        res.acceptance

        # Not settling has two causes that want opposite treatments, and telling
        # them apart is the whole point of this block.
        #
        # (a) The budget simply ran out while the run was still descending. The
        #     trust region caps how far one step may move the STATE, so the
        #     iteration count needed grows with the distance to travel — a 6×6 at
        #     U/t = 16.7 starts at E ≈ +145 and spends ~40 steps getting down. The
        #     right answer there is to keep going from the vector already found;
        #     restarting from zeros would throw that work away.
        # (b) The starting point could not be sampled at all (E is not finite), so
        #     there IS no trajectory to continue. Only then is the continuation
        #     ladder worth its cost: it re-approaches U from a small-U state that
        #     samples properly. Note the ablation — a ladder is not what fixes the
        #     large-U divergence, the trust region is; this is a narrow rescue, not
        #     the main path.
        restarts = 0
        while !converged && isfinite(E) && restarts < 2
            restarts += 1
            _report(
                callback,
                (
                    kind=:note,
                    message="used the whole iteration budget$(U == 0 ? "" : " at U/t = $U") and was still " *
                            "improving; continuing from the best vector (restart $restarts)."
                )
            )
            r2 = optimize_trust_region(sys, v, n_max; callback=callback, kwargs...)
            iters += r2.iterations
            rejects += r2.rejects
            r2.energy <= E && ((v, E, acceptance) = (r2.params, r2.energy, r2.acceptance))
            converged = r2.converged
        end

        if !isfinite(E)
            rungs = trust_region_U_ladder(float(U))
            if length(rungs) > 1
                _report(
                    callback,
                    (
                        kind=:note,
                        message="could not sample U/t = $U from a cold start; re-approaching " *
                                "along the continuation ladder $(round.(rungs, digits=2))."
                    )
                )
                v_rung = zeros(n_params)
                for (k, Uk) in enumerate(rungs)
                    sys_k = sys_at(Uk)
                    last = k == length(rungs)
                    rk = optimize_trust_region(
                        sys_k,
                        v_rung,
                        n_max;
                        max_iters=last ? 60 : 15,
                        label="[U/t = $(round(Uk, digits=2))] ",
                        callback=callback,
                        kwargs...
                    )
                    v_rung = rk.params
                    if last && rk.energy < E
                        v, E, converged, acceptance = v_rung, rk.energy, rk.converged, rk.acceptance
                    end
                end
            end
        end
    finally
        copy!(Random.default_rng(), rng_state)
    end

    _report(
        callback,
        (
            kind=:summary,
            name=name,
            converged=converged,
            energy=E,
            iterations=iters,
            rejects=rejects,
            acceptance=acceptance,
            reason=isfinite(E) ? "iteration budget exhausted" : "starting point could not be sampled",
            param_name=param_name,
            params=v
        )
    )
    return (
        params=v,
        energy=E,
        converged=converged,
        iterations=iters,
        rejects=rejects,
        acceptance=acceptance
    )
end
