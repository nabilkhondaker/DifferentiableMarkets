module Benchmarks

using ..Differentiation
using ..Diagnostics
using LinearAlgebra

export run_gradient_benchmark, GradientBenchmarkResult

struct GradientBenchmarkResult
    methods::Vector{String}
    gradients::Vector{Vector{Float64}}
    runtimes::Vector{Float64}
    diagnostics::Vector{GradientDiagnostics}
    reference_method::String
end

function run_gradient_benchmark(f, θ::AbstractVector;
                                methods=[FiniteDifference(step=1e-5), ForwardMode()],
                                reference_idx=2)
    results = [compute_gradient(f, θ, m) for m in methods]
    g_ref = results[reference_idx].gradient
    diags = [gradient_error_metrics(r.gradient, g_ref) for r in results]
    return GradientBenchmarkResult(
        [r.method for r in results],
        [r.gradient for r in results],
        [r.runtime for r in results],
        diags,
        results[reference_idx].method
    )
end

end
