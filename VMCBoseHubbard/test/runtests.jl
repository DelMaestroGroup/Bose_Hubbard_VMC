using Test, VMCBoseHubbard, LinearAlgebra, Random

@testset "VMCBoseHubbard" begin
    @testset "Jastrow hop ratio" begin
        include("test_hop_ratio.jl")
    end
    @testset "optimize_SR: callback, verdict, acceptance" begin
        include("test_optimize_SR.jl")
    end
    @testset "Trust-region driver" begin
        include("test_trust_region.jl")
    end
    @testset "Hamiltonian interface and the general sampler" begin
        include("test_hamiltonian.jl")
    end
    @testset "Pair-table Jastrow" begin
        include("test_pair_table.jl")
    end
end
