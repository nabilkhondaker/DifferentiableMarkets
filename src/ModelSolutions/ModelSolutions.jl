module ModelSolutions

using ..FinancialModels

export solve_analytical, AnalyticalSolution

struct AnalyticalSolution{T}
    value::T
    model::String
    params::Any
    metadata::Dict{String,Any}
end

function solve_analytical(p::BlackScholesParams; option=:call)
    price = option === :call ? black_scholes_call(p) : black_scholes_put(p)
    greeks = black_scholes_greeks(p; call=(option === :call))
    return AnalyticalSolution(price, "BlackScholes", p, Dict("greeks" => greeks))
end

function solve_analytical(p::OrnsteinUhlenbeckParams, t::Real)
    return AnalyticalSolution((mean=ou_mean(p, t), variance=ou_variance(p, t)),
                              "OrnsteinUhlenbeck", p, Dict("t" => t))
end

function solve_analytical(p::GeometricBrownianMotionParams, t::Real)
    return AnalyticalSolution((mean=gbm_mean(p, t), variance=gbm_variance(p, t)),
                              "GBM", p, Dict("t" => t))
end

end
