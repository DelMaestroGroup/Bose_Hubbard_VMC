# optimize_SR's switches change no number: the same seed gives the same κ and history
# with the block printing on or off, with or without a callback. The callback sees
# one :iteration event per history entry, and the result carries a verdict.

lat = Lattice1D(4)
sys = System(1.0, 4.0, 4, lat)
run(; kw...) = begin
    Random.seed!(11)
    optimize_SR(sys, GutzwillerWavefunction(1.0, 4), 4; num_walkers=20, num_MC_steps=600,
                num_equil_steps=100, block_size=20, max_iters=6, kw...)
end
a = redirect_stdout(devnull) do
    run()                                   # the old default: printing and progress bars
end
events = NamedTuple[]
b = run(; verbose=false, progress=false, callback=ev -> push!(events, ev))
wf, hist = b                                # the old two-value destructuring still works
@test a.wavefunction.κ == b.wavefunction.κ == wf.κ
@test [h.energy for h in a.history] == [h.energy for h in b.history]
@test all(h -> 0 <= h.acceptance <= 1, b.history)
@test b.converged isa Bool
@test first(events).kind === :start && first(events).name == "Gutzwiller"
@test count(e -> e.kind === :iteration, events) == length(b.history)
@test last(events).kind === :summary && last(events).params == b.wavefunction.κ
@test last(events).converged == b.converged
