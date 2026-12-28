# Analytical test cases from Anteneodo & Plastino (1999)
# -----------------------------------------------------

# Minimum value 0 occurs when there is complete certainty (exactly one outcome with
#  probability 1)
p = Probabilities([1.0])
@test information(StretchedExponential(), p) ≈ 0.0

# Maximal value occurs for uniform distribution
N = 10
up = Probabilities(repeat([1 / N], N))
b = 2
η = 2.0

@test information(StretchedExponential(η = η, base = b), up) ≈
    information_maximum(StretchedExponential(η = η, base = b), N)

# An experimental time series and probabilities estimator that gives a uniform
# probability distribution.
x = [repeat([0, 1], 5); 0]
est = OrdinalPatterns(m = 2)
@test information(StretchedExponential(η = η, base = b), est, x) ≈
    information_maximum(StretchedExponential(η = η, base = b), total_outcomes(est))

# Reduces to Shannon entropy in the same base for `η = 1`, and no distribution has a larger
# entropy than the uniform one.
q = Probabilities([0.5, 0.2, 0.2, 0.05, 0.05])
@testset "base = $b" for b in (2, MathConstants.e, 10)
    @test information(StretchedExponential(η = 1.0, base = b), q) ≈
        information(Shannon(base = b), q)
    for η in (0.5, 1.0, 2.0)
        e = StretchedExponential(η = η, base = b)
        @test 0 < information(e, q) < information_maximum(e, 5)
    end
end
