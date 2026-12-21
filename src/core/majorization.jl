export lorenz_curve, majorization_gaps, majorizes

"""
    lorenz_curve(p::AbstractVector{<:Real}) → S

Return the Lorenz curve `S` of `p`.

## Description

`p` is a probability mass function, typically a [`Probabilities`](@ref) instance. Only
its values are used: the outcomes they correspond to are not.

The Lorenz curve is the vector of partial sums
``S_k(p) = \\sum_{i=1}^k p_{[i]}``, ``k = 1, \\ldots, N``, of the decreasing
rearrangement ``p_{[1]} \\geq p_{[2]} \\geq \\cdots \\geq p_{[N]}`` of `p`
[marshall2011inequalities](@cite). The last element of `S` equals `sum(p)`, i.e. `1` for
normalized probabilities. Since the ``p_{[i]}`` are decreasing, `S` is concave in `k`
and, for normalized `p`, satisfies ``k/N \\leq S_k \\leq 1``. Moreover, ``S_k = k/N`` for all
`k` if and only if `p` is uniform, and ``S_k = 1`` for all `k` if and only if `p` puts all its
mass on one outcome.
Comparing the Lorenz curves of two distributions is how [`majorizes`](@ref) is defined.

See also: [`majorizes`](@ref), [`majorization_gaps`](@ref).
"""
lorenz_curve(p::AbstractVector{<:Real}) = cumsum(sort(p; rev = true))

"""
    majorization_gaps(p, q) → g

Return the gaps `g` between the Lorenz curves of `p` and `q`.

## Description

`p` and `q` are probability mass functions of equal length, and are expected to be
probabilities corresponding to the same outcome space, e.g. two [`Probabilities`](@ref)
instances estimated with the same [`OutcomeSpace`](@ref).

The gaps are the element-wise difference `g = lorenz_curve(p) .- lorenz_curve(q)`
between the [`lorenz_curve`](@ref)s of `p` and `q`. `p` [`majorizes`](@ref) `q` if and
only if all entries of `g` are non-negative, so the most negative entry measures how far
`p` is from majorizing `q`. For normalized probabilities, the last entry is zero up to
floating point error.

See also: [`majorizes`](@ref), [`lorenz_curve`](@ref).
"""
function majorization_gaps(p::AbstractVector{<:Real}, q::AbstractVector{<:Real})
    if length(p) != length(q)
        msg = "`p` and `q` must have the same length. " *
            "Got length(p) = $(length(p)) and length(q) = $(length(q))."
        throw(ArgumentError(msg))
    end
    return lorenz_curve(p) .- lorenz_curve(q)
end

"""
    majorizes(p, q; atol = 0.0, checknorm = true) → Bool

Return `true` if `p` majorizes `q`, written ``p \\succ q``.

## Description

`p` and `q` are probability mass functions of equal length, and are expected to be
probabilities corresponding to the same outcome space, e.g. two [`Probabilities`](@ref)
instances estimated with the same [`OutcomeSpace`](@ref). Only the values of `p` and `q`
enter the comparison: the outcomes they correspond to are not used.

`p` majorizes `q` if

```math
\\sum_{i=1}^k p_{[i]} \\geq \\sum_{i=1}^k q_{[i]} \\quad \\text{for all } k = 1, \\ldots, N,
```

where ``p_{[1]} \\geq \\cdots \\geq p_{[N]}`` and ``q_{[1]} \\geq \\cdots \\geq q_{[N]}`` are
the decreasing rearrangements of `p` and `q` [marshall2011inequalities](@cite). These
partial sums are the [`lorenz_curve`](@ref)s of `p` and `q`. Each inequality is tested
with tolerance `atol`, i.e. the partial sums of `p` may fall below those of `q` by at
most `atol`.

By default (`checknorm = true`), an `ArgumentError` is thrown unless both `p` and `q`
sum to `1`. Set `checknorm = false` to skip this check, e.g. to compare vectors with an
equal but non-unit total mass. No normalization is performed.

Majorization is a partial order that formalizes "more concentrated than":
``p \\succ q`` means that `p` is at least as concentrated as `q`. Equivalently,
``p \\succ q`` if and only if ``q = D p`` for some doubly stochastic matrix ``D``, i.e.
`q` is a convex combination of permutations of `p`. A vector with all its mass on one
outcome majorizes every other vector of the same length, and the uniform vector is
majorized by every other vector. Not all pairs of vectors are comparable: their Lorenz
curves can cross.

Information measures that are Schur-concave functions of the probabilities reverse this
order. This includes [`Shannon`](@ref) entropy, and [`Renyi`](@ref) and
[`Tsallis`](@ref) entropies of any positive order: if `majorizes(p, q)`, then
`information(m, p) ≤ information(m, q)` for each of these measures `m`. The converse
does not hold: a lower value of one of these measures does not imply majorization.

Majorization originates in the study of income inequality through the Lorenz curve
[lorenz1905methods](@cite), and it also characterizes which transformations between
entangled quantum states are possible [nielsen1999conditions](@cite).

## Example

```julia
p = Probabilities([0.7, 0.2, 0.1])
q = Probabilities([0.4, 0.4, 0.2])
majorizes(p, q)                                       # true
information(Shannon(), p) ≤ information(Shannon(), q) # true
```

See also: [`lorenz_curve`](@ref), [`majorization_gaps`](@ref).
"""
function majorizes(p::AbstractVector{<:Real}, q::AbstractVector{<:Real};
        atol::Real = 0.0, checknorm::Bool = true)
    if checknorm && !(sum(p) ≈ 1 && sum(q) ≈ 1)
        msg = "`p` and `q` must both sum to 1 (got sum(p) = $(sum(p)) and " *
            "sum(q) = $(sum(q))). Pass `Probabilities` instances, or set " *
            "`checknorm = false` to compare vectors with equal non-unit total mass."
        throw(ArgumentError(msg))
    end
    return all(g -> g ≥ -atol, majorization_gaps(p, q))
end
