module VMCBoseHubbard

# ── Dependencies ──────────────────────────────────────────────
using Random, Statistics
using LinearAlgebra
using ProgressMeter
using SpecialFunctions, LogExpFunctions

# ── Source files ──────────────────────────────────────────────
include("lattice/lattice.jl")
include("system/system.jl")
include("system/hamiltonian.jl")
include("lattice/coupling_shells.jl")
include("wavefunction/wavefunction.jl")
include("wavefunction/pair_table.jl")
include("MC/moves.jl")
include("MC/MC_integration.jl")
include("MC/hamiltonian_MC.jl")
include("MC/pair_table_MC.jl")
include("measurements/measurements.jl")
include("measurements/exact.jl")
include("optimizer/reporting.jl")
include("optimizer/gradient_descent.jl")
include("optimizer/trust_region.jl")

# ── Public API ────────────────────────────────────────────────
# Lattice
export AbstractLattice, GeneralLattice, Lattice1D, Lattice2D

# System
export System, hop_amplitude
export AbstractHamiltonian, HamiltonianSystem, BoseHubbardHamiltonian
export coupling_pair_shells

# Wavefunction
export GutzwillerWavefunction, JastrowWavefunction, PairTableJastrowWavefunction
export PairTableSystem, pair_table_nparams, chain_table_pairs

# MC
export MC_integration
export VMCResults

# Exact references (small systems)
export fock_basis, exact_hamiltonian, exact_vmc, optimize_exact

# Optimizer
export optimize_SR
export optimize_trust_region, run_trust_region, vmc_measure, adaptive_trust_default
export VMCConsoleReporter

end