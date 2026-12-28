using SpecialFunctions: gamma, gamma_inc

export StretchedExponential

"""
    StretchedExponential <: InformationMeasure
    StretchedExponential(; η = 2.0, base = 2)

The stretched exponential, or Anteneodo-Plastino, entropy [Anteneodo1999](@cite), used with
[`information`](@ref) to compute

```math
S_{\\eta}(p) = (\\log(base))^{-1/\\eta} \\sum_{i = 1}^N \\left[
\\Gamma \\left( \\dfrac{\\eta + 1}{\\eta}, - \\log(p_i) \\right) -
p_i \\Gamma \\left( \\dfrac{\\eta + 1}{\\eta} \\right) \\right],
```

where ``\\eta \\geq 0``, ``\\Gamma(\\cdot, \\cdot)`` is the upper incomplete Gamma
function, and ``\\Gamma(\\cdot) = \\Gamma(\\cdot, 0)`` is the Gamma function. The prefactor
is 1 for `base = ℯ`, which is the definition in [Anteneodo1999](@cite). Reduces to
[`Shannon`](@ref) entropy with the same `base` for `η = 1.0`.

The maximum entropy for `StrechedExponential` is a rather complicated expression involving
incomplete Gamma functions (see source code).
"""
Base.@kwdef struct StretchedExponential{Q, B} <: Entropy
    η::Q = 2.0
    base::B = 2

    function StretchedExponential(η::Q, base::B) where {Q <: Real, B <: Real}
        η >= 0 || throw(ArgumentError("Need η ≥ 0. Got η=$(η)."))
        new{Q, B}(η, base)
    end
end

function stretched_exponential(pᵢ, η)
    x = (η + 1) / η
    # Note gamma_inc(a, b) returns (lower, upper) incomplete gamma functions,
    # scaled by 1/Γ(b), so we multiply by gamma(x) to obtain the non-normalized
    # integral used in Anteneodo & Plastino (1999). See
    # https://specialfunctions.juliamath.org/stable/functions_list/#SpecialFunctions.gamma_inc
    Γx = gamma(x)

    return gamma_inc(x, -log(pᵢ))[2] * Γx - pᵢ * Γx
end

# The entropy is a sum of integrals of `(-log(x))^(1/η)`, so changing the base of the
# logarithm multiplies the entropy by a constant.
stretched_exponential_scale(e::StretchedExponential) = log(e.base)^(-1 / e.η)

function information(e::StretchedExponential, prob::Probabilities)
    probs = Iterators.filter(!iszero, prob.p)
    return stretched_exponential_scale(e) * sum(stretched_exponential(pᵢ, e.η) for pᵢ in probs)
end

function information_maximum(e::StretchedExponential, L::Int)
    x = (e.η + 1) / e.η
    Γx = gamma(x)
    # We need the scaled  *upper* incomplete gamma function, which is the second
    # entry in the tuple returned from `gamma_inc`.
    return stretched_exponential_scale(e) * (L * gamma_inc(x, log(L))[2] * Γx - Γx)
end
