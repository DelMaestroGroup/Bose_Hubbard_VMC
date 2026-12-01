# VMCBoseHubbard Documentation

`documentation.pdf` describes the original method: the Bose-Hubbard model, the
Gutzwiller and Jastrow wavefunctions and the stochastic-reconfiguration optimizer.
The Markdown pages below extend it with the machinery that moved here from
[Pigsfli.jl](https://github.com/DelMaestroGroup/Pigsfli.jl) in 2026, where it
optimized the guiding states of the projector Monte Carlo:

| Page | Contents |
|:---|:---|
| [method.md](method.md) | Variational Monte Carlo, the amplitudes with their bosonic measure, the hop ratios, the local energy of a general Hamiltonian, the symmetric proposal, the error bars, and stochastic reconfiguration |
| [trust_region.md](trust_region.md) | Why plain SR diverges on the Mott side, the trust-region driver that fixes it, the adaptive step and its measurements, and what is normal in a large-U optimization |
| [pair_table.md](pair_table.md) | The pair-table Jastrow of the three-level Rydberg chain: the ansatz and the study that chose it, the folded tables, the log-derivatives and gauge directions, the sampler |
| [shells.md](shells.md) | Displacement shells on a lattice with positions, and coupling shells on a graph |
| [interfaces.md](interfaces.md) | The extension points: the Hamiltonian interface, `vmc_measure`, the progress callback, and the reproducibility rules |

The source of the PDF is not in the repository. Whether the new material should
also go into that document, or the Markdown tree should replace it, is open.
