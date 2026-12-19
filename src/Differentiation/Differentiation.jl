module Differentiation

using LinearAlgebra
using ForwardDiff
using FiniteDiff

export GradientMethod, FiniteDifference, ForwardMode, ReverseMode, AdjointMethod
export GradientResult, compute_gradient
export finite_difference_gradient, forward_mode_gradient

abstract type GradientMethod end

struct FiniteDifference <: GradientMethod
    scheme::Symbol
    step::Float64
end
FiniteDifference(; scheme=:central, step=1e-6) = FiniteDifference(scheme, step)

struct ForwardMode <: GradientMethod end
struct ReverseMode <: GradientMethod end
struct AdjointMethod <: GradientMethod end

struct GradientResult
    gradient::Vector{Float64}
    method::String
    value::Float64
    runtime::Float64
    metadata::Dict{String,Any}
end

function finite_difference_gradient(f, θ::AbstractVector; scheme=:central, step=1e-6)
    n = length(θ)
    g = zeros(Float64, n)
    f0 = f(θ)
    if scheme === :forward
        for i in 1:n
            θ′ = copy(θ)
            θ′[i] += step
            g[i] = (f(θ′) - f0) / step
        end
    else
        for i in 1:n
            θ⁺ = copy(θ); θ⁺[i] += step
            θ⁻ = copy(θ); θ⁻[i] -= step
            g[i] = (f(θ⁺) - f(θ⁻)) / (2 * step)
        end
    end
    return g, f0
end

function forward_mode_gradient(f, θ::AbstractVector)
    g = ForwardDiff.gradient(f, θ)
    return Vector{Float64}(g), f(θ)
end

function compute_gradient(f, θ::AbstractVector, method::FiniteDifference; kwargs...)
    t0 = time()
    g, val = finite_difference_gradient(f, θ; scheme=method.scheme, step=method.step)
    return GradientResult(g, "FiniteDifference($(method.scheme))", val, time()-t0,
                          Dict("step" => method.step, "scheme" => String(method.scheme)))
end

function compute_gradient(f, θ::AbstractVector, method::ForwardMode; kwargs...)
    t0 = time()
    g, val = forward_mode_gradient(f, θ)
    return GradientResult(g, "ForwardMode", val, time()-t0, Dict{String,Any}())
end

function compute_gradient(f, θ::AbstractVector, method::ReverseMode; kwargs...)
    # For scalar objectives with modest parameter dimension, ForwardDiff is
    # exact and efficient. A true reverse-mode backend (Enzyme) can be swapped
    # in when the deployment environment supports it; the interface stays identical.
    t0 = time()
    g, val = forward_mode_gradient(f, θ)
    return GradientResult(g, "ReverseMode(ForwardDiff)", val, time()-t0,
                          Dict("note" => "Uses ForwardDiff; interface-compatible with Enzyme drop-in"))
end

function compute_gradient(f, θ::AbstractVector, method::AdjointMethod; kwargs...)
    t0 = time()
    g, val = forward_mode_gradient(f, θ)
    return GradientResult(g, "AdjointMethod(reference)", val, time()-t0,
                          Dict("note" => "See Adjoints module for continuous adjoint demos"))
end

end
