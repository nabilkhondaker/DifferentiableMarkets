module Objectives

using ..FinancialModels
using LinearAlgebra
using Statistics

export price_fitting_loss, parameter_recovery_loss
export BlackScholesPriceObjective, OURecoveryObjective, GBMMeanObjective

price_fitting_loss(model_prices, market_prices) = mean(abs2, model_prices .- market_prices)
parameter_recovery_loss(θ_est, θ_true) = sum(abs2, θ_est .- θ_true)

struct BlackScholesPriceObjective
    market_price::Float64
    fixed::NamedTuple
end

function (obj::BlackScholesPriceObjective)(θ::AbstractVector)
    if length(θ) == 1
        p = BlackScholesParams(S0=obj.fixed.S0, K=obj.fixed.K, T=obj.fixed.T,
                               r=obj.fixed.r, σ=θ[1])
    else
        p = BlackScholesParams(S0=obj.fixed.S0, K=obj.fixed.K, T=obj.fixed.T,
                               r=θ[1], σ=θ[2])
    end
    return abs2(black_scholes_call(p) - obj.market_price)
end

struct OURecoveryObjective
    target_mean::Float64
    target_var::Float64
    t::Float64
    X0::Float64
end

function (obj::OURecoveryObjective)(θ::AbstractVector)
    p = OrnsteinUhlenbeckParams(κ=θ[1], μ=θ[2], σ=θ[3], X0=obj.X0)
    m = ou_mean(p, obj.t)
    v = ou_variance(p, obj.t)
    return abs2(m - obj.target_mean) + abs2(v - obj.target_var)
end

struct GBMMeanObjective
    target_mean::Float64
    t::Float64
    S0::Float64
end

function (obj::GBMMeanObjective)(θ::AbstractVector)
    # θ = [μ]
    p = GeometricBrownianMotionParams(μ=θ[1], σ=0.2, S0=obj.S0)
    return abs2(gbm_mean(p, obj.t) - obj.target_mean)
end

end
