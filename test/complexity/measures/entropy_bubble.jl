using Test, ComplexityMeasures
using Random; rng = MersenneTwister(1234)

x = rand(rng, 1000)
est = BubbleEntropy(m = 5)
@test complexity(est, x) isa Real
@test 0.0 <= complexity_normalized(est, x) <= 1.0

# The embedding lag is used for both embeddings
y = cumsum(x .- 0.5) # correlated, so that the lag matters
@testset "τ = $τ" for τ in (1, 3)
    o₃, o₄ = BubbleSortSwaps(; m = 3, τ), BubbleSortSwaps(; m = 4, τ)
    def = Renyi(q = 2)
    Δh = information(def, o₄, y) - information(def, o₃, y)
    Δh_max = information_maximum(def, o₄, y) - information_maximum(def, o₃, y)

    est = BubbleEntropy(; m = 3, τ)
    @test complexity(est, y) ≈ Δh
    @test complexity_normalized(est, y) ≈ Δh / Δh_max
end
@test complexity(BubbleEntropy(τ = 1), y) != complexity(BubbleEntropy(τ = 3), y)
