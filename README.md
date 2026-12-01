# VMCBoseHubbard

Variational Monte Carlo for the Bose–Hubbard model: Gutzwiller and Jastrow
wavefunctions on any lattice given by its adjacency, optimized by stochastic
reconfiguration, with per-bond hopping amplitudes.

Beyond the Bose-Hubbard `System`, it optimizes a Jastrow vector for any
Hamiltonian whose off-diagonal terms each move one particle between two sites,
read through a small interface (`AbstractHamiltonian`), including the
pair-table Jastrow of a three-level Rydberg chain. The optimizer for the Jastrow
vectors is a trust-region stochastic reconfiguration with an adaptive step
(`run_trust_region`), which stays stable on the Mott side where plain SR diverges.

This package is the variational back end of
[Pigsfli.jl](https://github.com/DelMaestroGroup/Pigsfli.jl), which uses it to
optimize the guiding states its projector Monte Carlo starts from. It is
usable on its own. `documentation/documentation.pdf` describes the original
method, and the Markdown pages in `documentation/` (start at
`documentation/README.md`) derive the rest and describe the interfaces.

## Installation

Julia 1.11 or later. From the repository root:

```julia
] activate VMCBoseHubbard
] instantiate
```

The package lives in the `VMCBoseHubbard/` subdirectory; a project that depends
on it adds it with that `subdir`, as Pigsfli's `Project.toml` does.

## Tests

```julia
] activate VMCBoseHubbard
] test
```

## Examples

`VMCBoseHubbard/examples/gutzwiller_benchmark.jl` and `jastrow_benchmark.jl`
optimize each wavefunction over a range of interaction strengths and compare
against exact results.
