#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using DifferentiableMarkets
using DifferentiableMarkets.Validation
using DifferentiableMarkets.Experiments
using Printf

println("="^60)
println("Analytical Validation")
println("="^60)
ok, err, ana, fd = validate_black_scholes_greeks()
@printf("BS vega FD vs analytical: error=%.3e  ok=%s\n", err, ok)
ou = validate_ou_moments()
println("OU moments: mean_ok=$(ou.mean_ok) var_ok=$(ou.var_ok)")
r1 = experiment_01_analytical_bs_gradients()
println("Exp01 success=$(r1.success)")
println("Done.")
