#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using DifferentiableMarkets
using DifferentiableMarkets.Experiments

println("="^60)
println("Calibration Experiments")
println("="^60)
for id in ["02","03","07","08"]
    r = run_experiment(id)
    println("[$id] $(r.description) → $(r.success ? "PASS" : "FAIL")")
    for (k,v) in r.metrics
        !(v isa AbstractVector) && println("  $k = $v")
    end
end
println("Done.")
