"""
    DifferentiableMarkets

Differentiable numerical methods for financial-model calibration.

Research question: Can differentiable numerical methods make complex
financial models easier to calibrate while preserving numerical reliability?

This package implements financial models, multiple differentiation strategies,
calibration workflows, and quantitative gradient-reliability diagnostics.
"""
module DifferentiableMarkets

using LinearAlgebra
using Statistics
using Random
using Dates
using Printf

include("Utilities/Utilities.jl")
using .Utilities

include("FinancialModels/FinancialModels.jl")
using .FinancialModels

include("ModelSolutions/ModelSolutions.jl")
using .ModelSolutions

include("Solvers/Solvers.jl")
using .Solvers

include("Differentiation/Differentiation.jl")
using .Differentiation

include("Adjoints/Adjoints.jl")
using .Adjoints

include("Objectives/Objectives.jl")
using .Objectives

include("Constraints/Constraints.jl")
using .Constraints

include("Calibration/Calibration.jl")
using .Calibration

include("Optimization/Optimization.jl")
using .Optimization

include("Diagnostics/Diagnostics.jl")
using .Diagnostics

include("Benchmarks/Benchmarks.jl")
using .Benchmarks

include("Experiments/Experiments.jl")
using .Experiments

include("Validation/Validation.jl")
using .Validation

include("Visualization/Visualization.jl")
using .Visualization

# Public API
export BlackScholesParams, black_scholes_call, black_scholes_put
export black_scholes_delta, black_scholes_vega, black_scholes_theta
export black_scholes_rho, black_scholes_gamma, black_scholes_greeks
export OrnsteinUhlenbeckParams, ou_mean, ou_variance, ou_sample_path
export GeometricBrownianMotionParams, gbm_mean, gbm_variance, gbm_sample_path
export HestonParams, heston_euler_path
export SolverConfig, default_solver_config
export GradientMethod, FiniteDifference, ForwardMode, ReverseMode, AdjointMethod
export compute_gradient, GradientResult
export finite_difference_gradient, forward_mode_gradient
export CalibrationProblem, CalibrationResult, calibrate
export ParameterBounds, softplus, logistic, transform_to_constrained, transform_to_unconstrained, project_box!
export gradient_error_metrics, GradientDiagnostics, relative_error, cosine_similarity, sign_agreement
export run_gradient_benchmark, GradientBenchmarkResult
export run_experiment, ExperimentResult
export experiment_01_analytical_bs_gradients, experiment_02_bs_calibration
export experiment_03_ou_recovery, experiment_04_gbm_sensitivity
export experiment_05_fd_stepsize, experiment_06_forward_vs_fd
export experiment_07_calibration_init, experiment_08_constraints
export experiment_09_parameter_scaling, experiment_10_integrated_benchmark
export validate_black_scholes_greeks, validate_ou_moments
export set_seed!, ensure_dir

const PACKAGE_VERSION = v"0.1.0"
const PACKAGE_NAME = "DifferentiableMarkets"

end # module
