using Test
using DifferentiableMarkets
using DifferentiableMarkets.FinancialModels
using DifferentiableMarkets.Differentiation
using DifferentiableMarkets.Diagnostics
using DifferentiableMarkets.Validation
using DifferentiableMarkets.Experiments
using DifferentiableMarkets.Constraints
using DifferentiableMarkets.Adjoints
using LinearAlgebra

@testset "DifferentiableMarkets" begin

    @testset "Black–Scholes" begin
        p = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
        call = black_scholes_call(p)
        put  = black_scholes_put(p)
        @test call > 0
        @test abs(call - put - (p.S0 - p.K*exp(-p.r*p.T))) < 1e-10
        g = black_scholes_greeks(p)
        @test 0.5 < g.delta < 0.7
        @test g.vega > 0
        @test g.gamma > 0
    end

    @testset "OU moments" begin
        p = OrnsteinUhlenbeckParams(κ=1.0, μ=0.05, σ=0.02, X0=0.03)
        @test ou_mean(p, 0.0) ≈ p.X0
        @test ou_variance(p, 0.0) ≈ 0.0 atol=1e-15
        @test ou_mean(p, 100.0) ≈ p.μ atol=1e-8
    end

    @testset "GBM" begin
        p = GeometricBrownianMotionParams(μ=0.05, σ=0.2, S0=100.0)
        @test gbm_mean(p, 0.0) ≈ 100.0
        @test gbm_variance(p, 0.0) ≈ 0.0 atol=1e-15
    end

    @testset "Heston path" begin
        p = HestonParams()
        t, S, v = heston_euler_path(p, (0.0, 0.5); dt=0.01)
        @test length(t) == length(S) == length(v)
        @test all(v .>= 0)
        @test S[1] ≈ p.S0
    end

    @testset "Gradients" begin
        p = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
        f(θ) = black_scholes_call(BlackScholesParams(S0=p.S0, K=p.K, T=p.T, r=p.r, σ=θ[1]))
        ana = black_scholes_vega(p)
        fd  = compute_gradient(f, [p.σ], FiniteDifference(step=1e-5))
        fwd = compute_gradient(f, [p.σ], ForwardMode())
        @test abs(fwd.gradient[1] - ana) / ana < 1e-10
        @test abs(fd.gradient[1] - ana) / ana < 1e-4
        d = gradient_error_metrics(fwd.gradient, [ana])
        @test d.cosine ≈ 1.0 atol=1e-12
    end

    @testset "Transforms" begin
        u = [0.0, 0.0]
        kinds = [:positive, :unit]
        θ = transform_to_constrained(u, kinds)
        @test θ[1] > 0
        @test 0 < θ[2] < 1
        u2 = transform_to_unconstrained(θ, kinds)
        @test u2 ≈ u atol=1e-10
    end

    @testset "Validation helpers" begin
        ok, err, _, _ = validate_black_scholes_greeks()
        @test ok
        ou = validate_ou_moments()
        @test ou.mean_ok
        @test ou.var_ok
    end

    @testset "Adjoint reference" begin
        p = OrnsteinUhlenbeckParams(κ=1.0, μ=0.05, σ=0.02, X0=0.03)
        adj = continuous_adjoint_demo(p, 1.0)
        @test norm(adj.gradient - adj.analytical) / (norm(adj.analytical)+1e-12) < 1e-5
    end

    @testset "Experiments 01–10" begin
        for id in ["01","02","03","04","05","06","07","08","09","10"]
            r = run_experiment(id)
            @test r.success
        end
    end
end
