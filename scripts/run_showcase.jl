#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using DifferentiableMarkets
using DifferentiableMarkets.FinancialModels
using DifferentiableMarkets.Differentiation
using DifferentiableMarkets.Benchmarks
using DifferentiableMarkets.Experiments
using DifferentiableMarkets.Diagnostics
using DifferentiableMarkets.Adjoints
using Printf
using Random

Random.seed!(42)
println("="^70)
println("DifferentiableMarkets — Multi-Model Showcase")
println("="^70)

# 1. Gradient comparison
println("\n[1] Black–Scholes vega: analytical vs FD vs ForwardDiff")
p = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
f(θ) = black_scholes_call(BlackScholesParams(S0=p.S0, K=p.K, T=p.T, r=p.r, σ=θ[1]))
bench = run_gradient_benchmark(f, [p.σ]; methods=[FiniteDifference(step=1e-5), ForwardMode()], reference_idx=2)
for (m, g, rt, d) in zip(bench.methods, bench.gradients, bench.runtimes, bench.diagnostics)
    @printf("  %-28s grad=%.8f  rel_err=%.2e  cos=%.8f  t=%.4fs\n", m, g[1], d.rel_error, d.cosine, rt)
end
@printf("  Analytical vega             = %.8f\n", black_scholes_vega(p))

# 2–9 individual experiments
for id in ["01","02","03","04","05","06","07","08","09"]
    r = run_experiment(id)
    status = r.success ? "PASS" : "FAIL"
    println("\n[$id] $(r.description)  →  $status")
    for (k,v) in r.metrics
        if !(v isa AbstractVector) || length(v) <= 4
            println("    $k = $v")
        end
    end
end

# 10 integrated
println("\n[10] Integrated benchmark")
r10 = experiment_10_integrated_benchmark()
println("  Passed: $(r10.metrics["n_passed"]) / $(r10.metrics["n_experiments"])")
println("  Success flags: $(r10.metrics["successes"])")

# Adjoint demo
println("\n[Adjoint] OU ODE terminal-cost sensitivity")
ou = OrnsteinUhlenbeckParams(κ=1.2, μ=0.04, σ=0.015, X0=0.03)
adj = continuous_adjoint_demo(ou, 1.0)
@printf("  FD gradient   = %s\n", adj.gradient)
@printf("  Analytical    = %s\n", adj.analytical)

println("\n" * "="^70)
println("Showcase complete.")
println("="^70)
