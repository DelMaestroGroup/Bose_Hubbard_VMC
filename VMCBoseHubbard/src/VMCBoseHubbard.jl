module VMCBoseHubbard

# ── Dependencies ──────────────────────────────────────────────
using Random, Statistics
using LinearAlgebra
using ProgressMeter
using SpecialFunctions, LogExpFunctions

# ── Source files ──────────────────────────────────────────────
include("lattice/lattice.jl")
include("system/system.jl")
include("wavefunction/wavefunction.jl")
include("MC/moves.jl")
include("MC/MC_integration.jl")
include("measurements/measurements.jl")
include("optimizer/reporting.jl")
include("optimizer/gradient_descent.jl")
include("optimizer/trust_region.jl")

# ── Public API ────────────────────────────────────────────────
# Lattice
export AbstractLattice, GeneralLattice, Lattice1D, Lattice2D

# System
export System, hop_amplitude

# Wavefunction
export GutzwillerWavefunction, JastrowWavefunction

# MC
export MC_integration
export VMCResults

# Optimizer
export optimize_SR
export optimize_trust_region, run_trust_region, vmc_measure, adaptive_trust_default
export VMCConsoleReporter

end