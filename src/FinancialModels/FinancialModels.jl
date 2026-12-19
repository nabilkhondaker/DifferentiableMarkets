module FinancialModels

using LinearAlgebra
using Distributions
using Random

export AbstractParams
export BlackScholesParams, black_scholes_call, black_scholes_put
export black_scholes_delta, black_scholes_vega, black_scholes_theta
export black_scholes_rho, black_scholes_gamma, black_scholes_greeks
export OrnsteinUhlenbeckParams, ou_mean, ou_variance, ou_sample_path
export GeometricBrownianMotionParams, gbm_mean, gbm_variance, gbm_sample_path
export HestonParams, heston_euler_path

abstract type AbstractParams end

# ===================== Black–Scholes =====================

struct BlackScholesParams{T<:Real} <: AbstractParams
    S0::T
    K::T
    T::T
    r::T
    σ::T
end

function BlackScholesParams(; S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
    return BlackScholesParams(promote(Float64(S0), Float64(K), Float64(T), Float64(r), Float64(σ))...)
end

function _d1_d2(p::BlackScholesParams)
    sqrtT = sqrt(p.T)
    d1 = (log(p.S0 / p.K) + (p.r + 0.5 * p.σ^2) * p.T) / (p.σ * sqrtT)
    d2 = d1 - p.σ * sqrtT
    return d1, d2
end

function black_scholes_call(p::BlackScholesParams)
    d1, d2 = _d1_d2(p)
    return p.S0 * cdf(Normal(), d1) - p.K * exp(-p.r * p.T) * cdf(Normal(), d2)
end

function black_scholes_put(p::BlackScholesParams)
    call = black_scholes_call(p)
    return call - p.S0 + p.K * exp(-p.r * p.T)
end

function black_scholes_delta(p::BlackScholesParams; call=true)
    d1, _ = _d1_d2(p)
    Δ = cdf(Normal(), d1)
    return call ? Δ : Δ - 1.0
end

function black_scholes_vega(p::BlackScholesParams)
    d1, _ = _d1_d2(p)
    return p.S0 * pdf(Normal(), d1) * sqrt(p.T)
end

function black_scholes_theta(p::BlackScholesParams; call=true)
    d1, d2 = _d1_d2(p)
    term1 = -(p.S0 * pdf(Normal(), d1) * p.σ) / (2 * sqrt(p.T))
    term2 = p.r * p.K * exp(-p.r * p.T) * cdf(Normal(), d2)
    return call ? term1 - term2 : term1 + p.r * p.K * exp(-p.r * p.T) * cdf(Normal(), -d2)
end

function black_scholes_rho(p::BlackScholesParams; call=true)
    _, d2 = _d1_d2(p)
    return call ? p.K * p.T * exp(-p.r * p.T) * cdf(Normal(), d2) :
                  -p.K * p.T * exp(-p.r * p.T) * cdf(Normal(), -d2)
end

function black_scholes_gamma(p::BlackScholesParams)
    d1, _ = _d1_d2(p)
    return pdf(Normal(), d1) / (p.S0 * p.σ * sqrt(p.T))
end

function black_scholes_greeks(p::BlackScholesParams; call=true)
    return (
        price = call ? black_scholes_call(p) : black_scholes_put(p),
        delta = black_scholes_delta(p; call=call),
        vega  = black_scholes_vega(p),
        theta = black_scholes_theta(p; call=call),
        rho   = black_scholes_rho(p; call=call),
        gamma = black_scholes_gamma(p),
    )
end

# ===================== Ornstein–Uhlenbeck =====================

struct OrnsteinUhlenbeckParams{T<:Real} <: AbstractParams
    κ::T
    μ::T
    σ::T
    X0::T
end

function OrnsteinUhlenbeckParams(; κ=1.0, μ=0.05, σ=0.02, X0=0.03)
    return OrnsteinUhlenbeckParams(promote(Float64(κ), Float64(μ), Float64(σ), Float64(X0))...)
end

function ou_mean(p::OrnsteinUhlenbeckParams, t::Real)
    return p.X0 * exp(-p.κ * t) + p.μ * (1 - exp(-p.κ * t))
end

function ou_variance(p::OrnsteinUhlenbeckParams, t::Real)
    return (p.σ^2 / (2 * p.κ)) * (1 - exp(-2 * p.κ * t))
end

function ou_sample_path(p::OrnsteinUhlenbeckParams, tspan; dt=0.01, rng=Random.default_rng())
    t = collect(first(tspan):dt:last(tspan))
    n = length(t)
    X = zeros(n)
    X[1] = p.X0
    sqrt_dt = sqrt(dt)
    for i in 2:n
        dW = sqrt_dt * randn(rng)
        X[i] = X[i-1] + p.κ * (p.μ - X[i-1]) * dt + p.σ * dW
    end
    return t, X
end

# ===================== Geometric Brownian Motion =====================

struct GeometricBrownianMotionParams{T<:Real} <: AbstractParams
    μ::T
    σ::T
    S0::T
end

function GeometricBrownianMotionParams(; μ=0.05, σ=0.2, S0=100.0)
    return GeometricBrownianMotionParams(promote(Float64(μ), Float64(σ), Float64(S0))...)
end

function gbm_mean(p::GeometricBrownianMotionParams, t::Real)
    return p.S0 * exp(p.μ * t)
end

function gbm_variance(p::GeometricBrownianMotionParams, t::Real)
    return p.S0^2 * exp(2 * p.μ * t) * (exp(p.σ^2 * t) - 1)
end

function gbm_sample_path(p::GeometricBrownianMotionParams, tspan; dt=0.01, rng=Random.default_rng())
    t = collect(first(tspan):dt:last(tspan))
    n = length(t)
    S = zeros(n)
    S[1] = p.S0
    sqrt_dt = sqrt(dt)
    for i in 2:n
        dW = sqrt_dt * randn(rng)
        S[i] = S[i-1] * exp((p.μ - 0.5 * p.σ^2) * dt + p.σ * dW)
    end
    return t, S
end

# ===================== Heston SV =====================

struct HestonParams{T<:Real} <: AbstractParams
    μ::T
    κ::T
    θ::T
    ξ::T
    ρ::T
    S0::T
    v0::T
end

function HestonParams(; μ=0.05, κ=2.0, θ=0.04, ξ=0.3, ρ=-0.7, S0=100.0, v0=0.04)
    return HestonParams(promote(Float64(μ), Float64(κ), Float64(θ), Float64(ξ),
                                Float64(ρ), Float64(S0), Float64(v0))...)
end

"""
    heston_euler_path(p, tspan; dt=0.005, rng=...)

Full-truncation Euler–Maruyama path for Heston. Returns (t, S, v).
"""
function heston_euler_path(p::HestonParams, tspan; dt=0.005, rng=Random.default_rng())
    t = collect(first(tspan):dt:last(tspan))
    n = length(t)
    S = zeros(n)
    v = zeros(n)
    S[1] = p.S0
    v[1] = p.v0
    sqrt_dt = sqrt(dt)
    for i in 2:n
        z1 = randn(rng)
        z2 = p.ρ * z1 + sqrt(1 - p.ρ^2) * randn(rng)
        dW1 = sqrt_dt * z1
        dW2 = sqrt_dt * z2
        sqrt_v = sqrt(max(v[i-1], 0.0))
        S[i] = S[i-1] * exp((p.μ - 0.5 * max(v[i-1], 0.0)) * dt + sqrt_v * dW1)
        v[i] = max(v[i-1] + p.κ * (p.θ - max(v[i-1], 0.0)) * dt + p.ξ * sqrt_v * dW2, 0.0)
    end
    return t, S, v
end

end # module
