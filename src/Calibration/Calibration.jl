module Calibration

using LinearAlgebra
using ..Objectives
using ..Differentiation
using ..Constraints
using ..FinancialModels

export CalibrationProblem, CalibrationResult, calibrate

struct CalibrationProblem
    objective
    θ0::Vector{Float64}
    bounds::Union{Nothing,ParameterBounds}
    method::Symbol
    maxiters::Int
    grad_method::GradientMethod
    lr::Float64
end

function CalibrationProblem(objective, θ0, bounds, method, maxiters, grad_method; lr=0.1)
    return CalibrationProblem(objective, collect(Float64, θ0), bounds, method, maxiters, grad_method, lr)
end

struct CalibrationResult
    θ::Vector{Float64}
    loss::Float64
    gradient_norm::Float64
    iterations::Int
    converged::Bool
    history::Vector{Float64}
    metadata::Dict{String,Any}
end

"""
Projected gradient descent with simple adaptive step size.
Sufficient for the reliability studies in this package.
"""
function calibrate(prob::CalibrationProblem; tol=1e-10)
    θ = copy(prob.θ0)
    history = Float64[]
    lr = prob.lr
    for iter in 1:prob.maxiters
        gr = compute_gradient(prob.objective, θ, prob.grad_method)
        g = gr.gradient
        loss = gr.value
        push!(history, loss)
        gnorm = norm(g)
        if gnorm < tol || loss < 1e-14
            return CalibrationResult(θ, loss, gnorm, iter, true, history,
                Dict("optimizer" => "projected_gd", "grad_method" => gr.method, "final_lr" => lr))
        end
        θ .-= lr * g
        if prob.bounds !== nothing
            project_box!(θ, prob.bounds)
        end
        if iter > 3 && history[end] > history[max(1, end-1)]
            lr = max(lr * 0.5, 1e-8)
        elseif iter > 3 && history[end] < 0.9 * history[end-1]
            lr = min(lr * 1.1, 1.0)
        end
    end
    gr = compute_gradient(prob.objective, θ, prob.grad_method)
    return CalibrationResult(θ, gr.value, norm(gr.gradient), length(history), false, history,
        Dict("optimizer" => "projected_gd", "grad_method" => gr.method, "final_lr" => lr))
end

end
