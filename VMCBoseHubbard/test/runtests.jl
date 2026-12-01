using Test, VMCBoseHubbard

# The Jastrow hop ratio against a direct evaluation of log psi_J = -1/2 sum_ij v_ij n_i n_j,
# on a pair-shell table with two independent on-site shells (a two-sublattice cell),
# where v_aa != v_bb and the ratio must use both.
@testset "Jastrow hop ratio is the exact log-amplitude change" begin
    M = 4
    # shells: 1 = on-site of sublattice A (sites 1, 3), 2 = on-site of B (sites 2, 4),
    # 3 = nearest neighbour (A-B), 4 = next nearest (A-A or B-B)
    sub(i) = isodd(i) ? 1 : 2
    ps = [i == j ? sub(i) : (sub(i) != sub(j) ? 3 : 4) for i = 1:M, j = 1:M]
    lattice = (pair_shell=ps,)
    v = [0.9, 0.4, -0.2, 0.05]
    psi = VMCBoseHubbard.JastrowWavefunction(v)
    logpsi(n) = -0.5 * sum(v[ps[i, j]] * n[i] * n[j] for i = 1:M, j = 1:M)
    for n in ([1, 2, 0, 1], [2, 0, 1, 1], [0, 1, 3, 0], [1, 1, 1, 1]), a = 1:M, b = 1:M
        (a == b || n[a] == 0) && continue
        m = copy(n); m[a] -= 1; m[b] += 1
        @test VMCBoseHubbard.compute_delta_logpsi_realspace(n, a, b, psi, lattice) ≈
              logpsi(m) - logpsi(n) atol = 1e-12
    end
end
