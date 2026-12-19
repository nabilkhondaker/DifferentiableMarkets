module Experiments

using ..FinancialModels
using ..Objectives
using ..Differentiation
using ..Calibration
using ..Diagnostics
using ..Benchmarks
using ..Constraints
using ..Adjoints
using ..Utilities
using LinearAlgebra
using Random

export run_experiment, ExperimentResult
export experiment_01_analytical_bs_gradients, experiment_02_bs_calibration
export experiment_03_ou_recovery, experiment_04_gbm_sensitivity
export experiment_05_fd_stepsize, experiment_06_forward_vs_fd
export experiment_07_calibration_init, experiment_08_constraints
export experiment_09_parameter_scaling, experiment_10_integrated_benchmark

struct ExperimentResult
    id::String
    description::String
    metrics::Dict{String,Any}
    success::Bool
    notes::String
end

function run_experiment(id::String)
    id == "01" && return experiment_01_analytical_bs_gradients()
    id == "02" && return experiment_02_bs_calibration()
    id == "03" && return experiment_03_ou_recovery()
    id == "04" && return experiment_04_gbm_sensitivity()
    id == "05" && return experiment_05_fd_stepsize()
    id == "06" && return experiment_06_forward_vs_fd()
    id == "07" && return experiment_07_calibration_init()
    id == "08" && return experiment_08_constraints()
    id == "09" && return experiment_09_parameter_scaling()
    id == "10" && return experiment_10_integrated_benchmark()
    return ExperimentResult(id, "Unknown", Dict(), false, "Not implemented")
end

function experiment_01_analytical_bs_gradients()
    p = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
    f(θ) = black_scholes_call(BlackScholesParams(S0=p.S0, K=p.K, T=p.T, r=p.r, σ=θ[1]))
    ana = black_scholes_vega(p)
    fd  = compute_gradient(f, [p.σ], FiniteDifference(scheme=:central, step=1e-5))
    fwd = compute_gradient(f, [p.σ], ForwardMode())
    d_fd  = gradient_error_metrics(fd.gradient, [ana])
    d_fwd = gradient_error_metrics(fwd.gradient, [ana])
    metrics = Dict(
        "analytical_vega" => ana,
        "fd_grad" => fd.gradient[1],
        "fwd_grad" => fwd.gradient[1],
        "fd_rel_error" => d_fd.rel_error,
        "fwd_rel_error" => d_fwd.rel_error,
        "fwd_cosine" => d_fwd.cosine,
    )
    success = d_fwd.rel_error < 1e-10 && d_fd.rel_error < 1e-4
    return ExperimentResult("01", "Analytical Black–Scholes gradients", metrics, success,
                            "ForwardDiff matches analytical vega to high precision")
end

function experiment_02_bs_calibration()
    true_σ = 0.25
    p_true = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.03, σ=true_σ)
    market = black_scholes_call(p_true)
    obj = BlackScholesPriceObjective(market, (S0=100.0, K=100.0, T=1.0, r=0.03))
    θ0 = [0.15]
    prob = CalibrationProblem(obj, θ0, ParameterBounds([1e-4], [2.0]), :gd, 200, ForwardMode(); lr=0.05)
    res = calibrate(prob)
    metrics = Dict(
        "true_σ" => true_σ,
        "recovered_σ" => res.θ[1],
        "final_loss" => res.loss,
        "iterations" => res.iterations,
        "converged" => res.converged,
        "abs_error" => abs(res.θ[1] - true_σ),
    )
    success = abs(res.θ[1] - true_σ) < 5e-3
    return ExperimentResult("02", "Black–Scholes σ calibration", metrics, success, "Recover volatility from price")
end

function experiment_03_ou_recovery()
    true_p = OrnsteinUhlenbeckParams(κ=1.5, μ=0.04, σ=0.015, X0=0.03)
    t = 1.0
    obj = OURecoveryObjective(ou_mean(true_p, t), ou_variance(true_p, t), t, true_p.X0)
    θ0 = [1.0, 0.03, 0.02]
    bounds = ParameterBounds([0.05, -0.5, 1e-5], [5.0, 0.5, 0.5])
    prob = CalibrationProblem(obj, θ0, bounds, :gd, 300, ForwardMode(); lr=0.08)
    res = calibrate(prob)
    err = norm(res.θ .- [true_p.κ, true_p.μ, true_p.σ])
    metrics = Dict("true" => [true_p.κ, true_p.μ, true_p.σ], "recovered" => res.θ,
                   "final_loss" => res.loss, "param_error" => err, "iterations" => res.iterations)
    success = err < 0.08
    return ExperimentResult("03", "OU moment recovery", metrics, success, "Recover κ,μ,σ from moments")
end

function experiment_04_gbm_sensitivity()
    p = GeometricBrownianMotionParams(μ=0.08, σ=0.25, S0=100.0)
    t = 1.0
    # Analytical ∂E[S_t]/∂μ = S0 * t * exp(μ t)
    ana = p.S0 * t * exp(p.μ * t)
    f(θ) = gbm_mean(GeometricBrownianMotionParams(μ=θ[1], σ=p.σ, S0=p.S0), t)
    fwd = compute_gradient(f, [p.μ], ForwardMode())
    fd  = compute_gradient(f, [p.μ], FiniteDifference(step=1e-6))
    d = gradient_error_metrics(fwd.gradient, [ana])
    metrics = Dict("analytical" => ana, "fwd" => fwd.gradient[1], "fd" => fd.gradient[1],
                   "rel_error" => d.rel_error, "cosine" => d.cosine)
    success = d.rel_error < 1e-10
    return ExperimentResult("04", "GBM mean sensitivity", metrics, success, "Analytical vs AD for ∂E[S]/∂μ")
end

function experiment_05_fd_stepsize()
    p = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
    ana = black_scholes_vega(p)
    f(θ) = black_scholes_call(BlackScholesParams(S0=p.S0, K=p.K, T=p.T, r=p.r, σ=θ[1]))
    steps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    errs = Float64[]
    for h in steps
        g, _ = finite_difference_gradient(f, [p.σ]; scheme=:central, step=h)
        push!(errs, abs(g[1] - ana) / (abs(ana) + 1e-16))
    end
    best_idx = argmin(errs)
    metrics = Dict("steps" => steps, "rel_errors" => errs, "best_step" => steps[best_idx],
                   "best_error" => errs[best_idx], "analytical" => ana)
    # Classic U-shape: middle steps should be best
    success = errs[best_idx] < 1e-6 && best_idx >= 3 && best_idx <= 6
    return ExperimentResult("05", "Finite-difference step-size study", metrics, success,
                            "Demonstrates truncation vs cancellation trade-off")
end

function experiment_06_forward_vs_fd()
    p = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
    # Calibrate both r and σ → 2 parameters
    f(θ) = begin
        pp = BlackScholesParams(S0=p.S0, K=p.K, T=p.T, r=θ[1], σ=θ[2])
        black_scholes_call(pp)
    end
    θ = [p.r, p.σ]
    bench = run_gradient_benchmark(f, θ;
                                   methods=[FiniteDifference(step=1e-5), ForwardMode(), ReverseMode()],
                                   reference_idx=2)
    metrics = Dict(
        "methods" => bench.methods,
        "gradients" => bench.gradients,
        "runtimes" => bench.runtimes,
        "rel_errors" => [d.rel_error for d in bench.diagnostics],
        "cosines" => [d.cosine for d in bench.diagnostics],
    )
    success = all(d.cosine > 0.999 for d in bench.diagnostics)
    return ExperimentResult("06", "Forward-mode vs finite differences (2 params)", metrics, success,
                            "Multi-parameter gradient agreement")
end

function experiment_07_calibration_init()
    true_σ = 0.22
    p_true = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.04, σ=true_σ)
    market = black_scholes_call(p_true)
    obj = BlackScholesPriceObjective(market, (S0=100.0, K=100.0, T=1.0, r=0.04))
    inits = [0.05, 0.10, 0.15, 0.30, 0.40, 0.60]
    recovered = Float64[]
    for σ0 in inits
        prob = CalibrationProblem(obj, [σ0], ParameterBounds([1e-4], [2.0]), :gd, 150, ForwardMode(); lr=0.08)
        res = calibrate(prob)
        push!(recovered, res.θ[1])
    end
    errs = abs.(recovered .- true_σ)
    metrics = Dict("inits" => inits, "recovered" => recovered, "errors" => errs,
                   "max_error" => maximum(errs), "mean_error" => mean(errs))
    success = maximum(errs) < 0.02
    return ExperimentResult("07", "Calibration initialization sensitivity", metrics, success,
                            "Recovery from multiple initial guesses")
end

function experiment_08_constraints()
    # Positive parameter via softplus transform
    true_σ = 0.3
    p_true = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=true_σ)
    market = black_scholes_call(p_true)
    fixed = (S0=100.0, K=100.0, T=1.0, r=0.05)
    # Optimize in unconstrained space
    function obj_u(u)
        σ = softplus(u[1])
        p = BlackScholesParams(S0=fixed.S0, K=fixed.K, T=fixed.T, r=fixed.r, σ=σ)
        return abs2(black_scholes_call(p) - market)
    end
    u0 = [invsoftplus(0.15)]
    # Simple GD in unconstrained space
    u = copy(u0)
    for _ in 1:100
        gr = compute_gradient(obj_u, u, ForwardMode())
        u .-= 0.2 * gr.gradient
    end
    σ_rec = softplus(u[1])
    metrics = Dict("true_σ" => true_σ, "recovered_σ" => σ_rec, "abs_error" => abs(σ_rec - true_σ),
                   "unconstrained_u" => u[1])
    success = abs(σ_rec - true_σ) < 0.01
    return ExperimentResult("08", "Constrained optimization via softplus", metrics, success,
                            "Positive volatility enforced by smooth transform")
end

function experiment_09_parameter_scaling()
    # Compare well-scaled vs poorly-scaled σ
    p = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
    f_good(θ) = black_scholes_call(BlackScholesParams(S0=p.S0, K=p.K, T=p.T, r=p.r, σ=θ[1]))
    # Poor scaling: work with σ*100
    f_bad(θ) = black_scholes_call(BlackScholesParams(S0=p.S0, K=p.K, T=p.T, r=p.r, σ=θ[1]/100))
    g_good = compute_gradient(f_good, [0.2], ForwardMode())
    g_bad  = compute_gradient(f_bad,  [20.0], ForwardMode())
    # After chain rule, g_bad should be ≈ g_good / 100
    ratio = g_bad.gradient[1] / (g_good.gradient[1] + 1e-16)
    metrics = Dict("g_good" => g_good.gradient[1], "g_bad" => g_bad.gradient[1],
                   "expected_ratio" => 0.01, "actual_ratio" => ratio,
                   "rel_dev" => abs(ratio - 0.01) / 0.01)
    success = abs(ratio - 0.01) / 0.01 < 1e-6
    return ExperimentResult("09", "Parameter scaling effect on gradients", metrics, success,
                            "Illustrates how parameterization affects gradient magnitude")
end

function experiment_10_integrated_benchmark()
    results = [
        experiment_01_analytical_bs_gradients(),
        experiment_02_bs_calibration(),
        experiment_03_ou_recovery(),
        experiment_04_gbm_sensitivity(),
        experiment_05_fd_stepsize(),
        experiment_06_forward_vs_fd(),
        experiment_07_calibration_init(),
        experiment_08_constraints(),
        experiment_09_parameter_scaling(),
    ]
    n_ok = count(r -> r.success, results)
    metrics = Dict("n_experiments" => length(results), "n_passed" => n_ok,
                   "ids" => [r.id for r in results],
                   "successes" => [r.success for r in results])
    success = n_ok == length(results)
    return ExperimentResult("10", "Integrated multi-experiment benchmark", metrics, success,
                            "$n_ok / $(length(results)) experiments passed")
end

end
