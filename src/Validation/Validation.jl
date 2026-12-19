module Validation

using ..FinancialModels
using ..Differentiation
using ..Diagnostics

export validate_black_scholes_greeks, validate_ou_moments

function validate_black_scholes_greeks(; tol=1e-5)
    p = BlackScholesParams(S0=100.0, K=105.0, T=0.5, r=0.04, σ=0.22)
    greeks = black_scholes_greeks(p)
    f(θ) = black_scholes_call(BlackScholesParams(S0=p.S0, K=p.K, T=p.T, r=p.r, σ=θ[1]))
    fd = compute_gradient(f, [p.σ], FiniteDifference(step=1e-5))
    err = abs(fd.gradient[1] - greeks.vega)
    return err < tol, err, greeks.vega, fd.gradient[1]
end

function validate_ou_moments()
    p = OrnsteinUhlenbeckParams(κ=2.0, μ=0.05, σ=0.01, X0=0.04)
    t = 2.0
    m = ou_mean(p, t)
    v = ou_variance(p, t)
    asym_var = p.σ^2 / (2 * p.κ)
    return (mean_ok = abs(m - p.μ) < 0.01,
            var_ok  = abs(v - asym_var) < 0.001,
            mean=m, var=v, asym_var=asym_var)
end

end
