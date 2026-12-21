using ComplexityMeasures, Test
using DelayEmbeddings: embed
using StateSpaceSets: StateSpaceSet
using Random; rng = MersenneTwister(1234)

# Constructor
@test BubbleSortSwaps(; m = 3, τ = 1) isa BubbleSortSwaps
@test BubbleSortSwaps(; m = 3, τ = 1) isa ComplexityMeasures.CountBasedOutcomeSpace

# Codify
x = rand(rng, 100000) # enough points to cover the outcome space for small `m`
m = 3
o = BubbleSortSwaps(; m = m, τ = 1)
observed_outs = codify(o, x)
@test length(observed_outs) == length(x) - (m - 1)

# Outcomes
o = BubbleSortSwaps(; m = 3, τ = 1)
cts, outs = counts_and_outcomes(o, x)
@test total_outcomes(o) == (m * (m - 1) / 2) + 1
@test total_outcomes(o, x) == total_outcomes(o)
@test outcome_space(o) == collect(0:(total_outcomes(o) - 1)) # 0 included, so 1 less
@test outs == outcome_space(o) # should be enough points in `x` to be true

# State space sets are already embedded, so the embedding step is skipped
@testset "StateSpaceSet input" begin
    # 0, 1, 2 and 3 swaps are needed to sort these state vectors
    s = StateSpaceSet([[1, 2, 3], [1, 3, 2], [2, 3, 1], [3, 2, 1]])
    @test codify(BubbleSortSwaps(; m = 3), s) == [0, 1, 2, 3]

    y = rand(rng, 1000)
    for (m, τ) in ((2, 1), (3, 1), (4, 3))
        o = BubbleSortSwaps(; m, τ)
        y_embedded = embed(y, m, τ)
        @test codify(o, y_embedded) == codify(o, y)
        @test counts_and_outcomes(o, y_embedded) == counts_and_outcomes(o, y)
        @test information(Shannon(), o, y_embedded) == information(Shannon(), o, y)
    end

    # The lag plays no role when there is no embedding
    y_embedded = embed(y, 3, 1)
    @test codify(BubbleSortSwaps(; m = 3, τ = 5), y_embedded) ==
        codify(BubbleSortSwaps(; m = 3, τ = 1), y_embedded)

    # Dimension mismatch
    @test_throws ArgumentError codify(BubbleSortSwaps(; m = 4), y_embedded)
    @test_throws ArgumentError counts_and_outcomes(BubbleSortSwaps(; m = 2), y_embedded)
end
