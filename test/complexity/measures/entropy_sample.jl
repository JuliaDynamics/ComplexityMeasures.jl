using ComplexityMeasures, Test
using Random: Xoshiro

@test_throws UndefKeywordError SampleEntropy()

# Analytical examples seem to be lacking in the literature. As a next-best-test,
# we just check that we get a sample entropy sufficiently close to zero for a completely
# regular signal.
N = 6000
c = SampleEntropy(m = 2, τ = 1, r = 0.1)
x = repeat([-5.0:5 |> collect; 4.0:-1:-4 |> collect], N ÷ 20);
@test round(complexity(c, x), digits = 3) == 0.0
@test round(complexity_normalized(c, x), digits = 3) == 0.0

# Conversely, a non-regular signal should result in a sample entropy
# greater than zero.
x = rand(N)
@test round(complexity(c, x), digits = 2) > 0.0
@test round(complexity_normalized(c, x), digits = 2) > 0.0

# Automatically deducing radius
@test round(complexity(SampleEntropy(x, m = 2, τ = 1), x), digits = 2) > 0.0

# Integer input gives the same result as the same values stored as floats, also when
# differences between the integers overflow (issue #334).
@testset "integer input: $T" for T in (UInt8, UInt32, Int8, Int64)
    x = rand(Xoshiro(1234), T, 1000)
    c = SampleEntropy(x)
    @test complexity(c, x) ≈ complexity(c, Float64.(x))
    @test 0 ≤ complexity_normalized(c, x) ≤ 1
end
