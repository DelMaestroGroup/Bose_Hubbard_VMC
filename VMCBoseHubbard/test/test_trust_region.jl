# The trust-region driver (optimizer/trust_region.jl).
#
# 1. A deterministic quadratic "measurement" plugged in through vmc_measure: the
#    driver walks to the minimum under its caps, with or without the adaptive step.
# 2. A start that cannot be sampled at large U sends the driver down the U ladder.
# 3. On the Bose-Hubbard System: the adaptive rule is off by default, the result is
#    reproducible from the seed, the caller's random stream is restored, and the
#    optimized vector lowers the sampled energy.

# A noise-free quadratic energy E(v) = ½ (v − v*)ᵀ A (v − v*) + E0, metric I.
struct _Quadratic
    A::Matrix{Float64}
    vstar::Vector{Float64}
    sampleable::Bool
end
function VMCBoseHubbard.vmc_measure(q::_Quadratic, v, n_max::Int; kw...)
    d = v .- q.vstar
    E = q.sampleable ? 0.5 * dot(d, q.A * d) - 1.0 : Inf
    K = length(v)
    return (
        mean_energy=E,
        sem_energy=1e-9,
        gradient=q.A * d,
        gradient_standard_error=fill(1e-9, K),
        metric=Matrix{Float64}(I, K, K),
        acceptance_ratio=0.5
    )
end

@testset "quadratic: reaches the minimum under the caps" begin
    A = [2.0 0.3 0.0; 0.3 1.0 0.1; 0.0 0.1 4.0]
    vstar = [0.8, -0.4, 0.3]
    q = _Quadratic(A, vstar, true)
    @test adaptive_trust_default(q)
    for adaptive in (false, true)
        events = NamedTuple[]
        r = optimize_trust_region(q, zeros(3), 1; eta=0.5, max_iters=400, adaptive_trust=adaptive,
                                  callback=ev -> push!(events, ev))
        @test r.converged
        # The FS-collapse test stops once the reference step is 5% of the cap.
        @test norm(r.params .- vstar) < 1e-2
        @test r.energy + 1.0 < 1e-4
        # Every accepted step respects both caps.
        steps = [e.fs_step for e in events if e.kind === :iteration]
        @test !isempty(steps) && maximum(steps) <= VMCBoseHubbard.TRUST_REGION_FS_STEP + 1e-12
    end
end

@testset "quadratic: an unsampleable start takes the U ladder" begin
    A = Matrix{Float64}(I, 2, 2)
    # Only the largest U is unsampleable; every rung below it samples.
    sys_at(U) = _Quadratic(A, [0.2, 0.1], U < 20.0)
    events = NamedTuple[]
    r = run_trust_region(sys_at, 2, 32.0, 1, 1234; callback=ev -> push!(events, ev))
    @test any(e -> e.kind === :note && occursin("continuation ladder", e.message), events)
    @test last(events).kind === :summary
    @test VMCBoseHubbard.trust_region_U_ladder(32.0) == [4.0, 8.0, 16.0, 32.0]
    @test VMCBoseHubbard.trust_region_U_ladder(3.0) == [3.0]
    @test r.params == zeros(2) || !isfinite(r.energy)   # the last rung is unsampleable too
end

@testset "Bose-Hubbard System: fixed rule, seeded, stream restored" begin
    lat = Lattice1D(6)
    sys_at(U) = System(1.0, U, 6, lat)
    @test !adaptive_trust_default(sys_at(4.0))
    kw = (num_walkers=40, num_MC_steps=2000, num_equil_steps=300, block_size=40, max_iters=12)
    Random.seed!(99)
    before = rand()
    Random.seed!(99)
    r1 = run_trust_region(sys_at, lat.n_shells, 4.0, 6, hash(:bh_test); kw...)
    @test rand() == before                      # the caller's stream is untouched
    r2 = run_trust_region(sys_at, lat.n_shells, 4.0, 6, hash(:bh_test); kw...)
    @test r1.params == r2.params && r1.energy == r2.energy
    @test length(r1.params) == lat.n_shells && all(isfinite, r1.params)
    # The optimized vector beats the uncorrelated state, measured with one fresh stream.
    m(v) = (Random.seed!(5); vmc_measure(sys_at(4.0), v, 6; num_walkers=100,
                                         num_MC_steps=4000, num_equil_steps=500, block_size=100))
    E0, Ev = m(zeros(lat.n_shells)), m(r1.params)
    @test Ev.mean_energy < E0.mean_energy - 3 * hypot(Ev.sem_energy, E0.sem_energy)
end
