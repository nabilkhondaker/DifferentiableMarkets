module Solvers

export SolverConfig, default_solver_config

struct SolverConfig
    alg::String
    reltol::Float64
    abstol::Float64
    dt::Float64
    maxiters::Int
end

function default_solver_config(; reltol=1e-6, abstol=1e-8, dt=0.01, maxiters=1_000_000)
    return SolverConfig("EM", reltol, abstol, dt, maxiters)
end

end
