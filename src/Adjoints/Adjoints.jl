module Adjoints

using ..FinancialModels
using LinearAlgebra

export continuous_adjoint_demo

"""
Exact sensitivity of terminal cost J = x(T)^2 for the deterministic OU ODE
dx/dt = κ(μ - x). Used as a reference for adjoint-method validation.
"""
function continuous_adjoint_demo(p::OrnsteinUhlenbeckParams, T=1.0)
    function terminal_cost(θ)
        κ, μ = θ[1], θ[2]
        xT = p.X0 * exp(-κ * T) + μ * (1 - exp(-κ * T))
        return xT^2
    end
    θ = [p.κ, p.μ]
    ε = 1e-7
    g = zeros(2)
    for i in 1:2
        θ⁺ = copy(θ); θ⁺[i] += ε
        θ⁻ = copy(θ); θ⁻[i] -= ε
        g[i] = (terminal_cost(θ⁺) - terminal_cost(θ⁻)) / (2ε)
    end
    # Analytical gradient for verification
    xT = p.X0 * exp(-p.κ * T) + p.μ * (1 - exp(-p.κ * T))
    # ∂xT/∂κ = -T*(X0-μ)*exp(-κT), ∂xT/∂μ = 1-exp(-κT)
    dx_dκ = -T * (p.X0 - p.μ) * exp(-p.κ * T)
    dx_dμ = 1 - exp(-p.κ * T)
    g_ana = [2 * xT * dx_dκ, 2 * xT * dx_dμ]
    return (gradient=g, analytical=g_ana, value=terminal_cost(θ), method="OU-ODE-adjoint-reference")
end

end
