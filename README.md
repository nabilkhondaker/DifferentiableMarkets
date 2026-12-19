# DifferentiableMarkets

**Differentiable Numerical Methods for Financial-Model Calibration**

A research-grade Julia package that investigates when gradients obtained by differentiating through financial models are trustworthy for calibration and sensitivity analysis.

> **Research question**  
> Can differentiable numerical methods make complex financial models easier to calibrate, optimize, and validate *while preserving numerical reliability*?

📢 **Release Notice:** This repository contains the complete codebase for this project, engineered between *March 10, 2026* and *December 18, 2026*. The work was developed intermittently alongside other research software and has been packaged in full for public viewing and use. The focus is gradient reliability for calibration and sensitivity — finite differences versus forward-mode AD on controlled financial models — not a trading system and not a claim of market edge.

Automatic differentiation through a model does **not** automatically guarantee that the resulting gradient faithfully represents the intended mathematical sensitivity. DifferentiableMarkets quantifies accuracy, stability, and calibration impact of multiple differentiation strategies.

---

## Features

| Area | Implemented |
|------|-------------|
| **Models** | Black–Scholes (analytical + Greeks), Ornstein–Uhlenbeck, Geometric Brownian Motion, Heston SV (Euler paths) |
| **Differentiation** | Finite differences (forward/central), Forward-mode AD (ForwardDiff), unified `compute_gradient` API |
| **Calibration** | Price-fitting & moment-recovery objectives, projected GD, box constraints, softplus/logistic transforms |
| **Diagnostics** | Absolute/relative error, cosine similarity, sign agreement, component-wise errors |
| **Experiments** | 10 reproducible experiments covering gradients, calibration, step-size, scaling, constraints, init sensitivity |
| **Validation** | Analytical BS Greeks, OU moments, adjoint reference for OU ODE |
| **Scripts** | `run_showcase.jl`, `run_analytical_validation.jl`, `run_calibration.jl` |
| **Tests** | Full `test/runtests.jl` covering models, gradients, experiments 01–10 |

---

## Installation

```bash
cd differentiable-markets
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Dependencies (resolved automatically): ForwardDiff, FiniteDiff, Distributions, StableRNGs, BenchmarkTools, and Julia stdlibs.

---

## Quick Start

```bash
# Full showcase (all experiments + gradient comparison)
julia --project=. scripts/run_showcase.jl

# Analytical validation only
julia --project=. scripts/run_analytical_validation.jl

# Calibration experiments
julia --project=. scripts/run_calibration.jl

# Unit + integration tests
julia --project=. -e 'using Pkg; Pkg.test()'
```

### Minimal REPL example

```julia
using DifferentiableMarkets

p = BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=0.2)
println(black_scholes_call(p))
println(black_scholes_greeks(p))

# Gradient of call price w.r.t. volatility
f(θ) = black_scholes_call(BlackScholesParams(S0=100.0, K=100.0, T=1.0, r=0.05, σ=θ[1]))
g_fwd = compute_gradient(f, [0.2], ForwardMode())
g_fd  = compute_gradient(f, [0.2], FiniteDifference(step=1e-5))
println(g_fwd.gradient, " vs analytical ", black_scholes_vega(p))
```

---

## Mathematical Overview

Calibration solves

\[
\theta^\star = \arg\min_{\theta\in\Theta} \mathcal{L}\bigl(F(\theta), y_{\mathrm{obs}}\bigr).
\]

Reliable first-order information \(\nabla_\theta\mathcal{L}\) is essential. DifferentiableMarkets compares:

1. **Finite differences** — configurable step; subject to truncation vs. cancellation.
2. **Forward-mode AD** — dual-number / JVP style via ForwardDiff; exact for smooth code.
3. **Reference analytical derivatives** — Black–Scholes Greeks, OU/GBM closed forms.
4. **Adjoint-style references** — exact sensitivity of terminal cost for the OU ODE.

Error metrics:

- Absolute / relative error  
- Cosine similarity  
- Sign agreement  

---

## Experiments

| ID | Description | Success criterion |
|----|-------------|-------------------|
| 01 | Analytical BS gradients (FD + ForwardDiff vs vega) | ForwardDiff rel. error < 1e-10 |
| 02 | Recover σ from synthetic BS price | \|σ̂ − σ\| < 5e-3 |
| 03 | Recover OU (κ,μ,σ) from terminal moments | parameter error < 0.08 |
| 04 | GBM mean sensitivity ∂E[S]/∂μ | ForwardDiff matches analytical |
| 05 | Finite-difference step-size U-curve | Best step yields rel. error < 1e-6 |
| 06 | Multi-parameter (r,σ) gradient agreement | All methods cosine > 0.999 |
| 07 | Calibration from multiple initializations | Max recovery error < 0.02 |
| 08 | Softplus transform for positive σ | Recovery error < 0.01 |
| 09 | Parameter scaling effect on gradient magnitude | Chain-rule ratio correct |
| 10 | Integrated benchmark of 01–09 | All pass |

Run any experiment:

```julia
using DifferentiableMarkets
r = run_experiment("05")
println(r.success, "  ", r.metrics)
```

---

## Package Structure

```
src/
├── DifferentiableMarkets.jl      # main module + exports
├── FinancialModels/             # BS, OU, GBM, Heston
├── Differentiation/             # FD, ForwardDiff, unified API
├── Diagnostics/                 # error metrics
├── Objectives/                  # calibration losses
├── Constraints/                 # bounds + softplus/logistic
├── Calibration/                 # projected GD runner
├── Adjoints/                    # OU ODE sensitivity reference
├── Experiments/                 # 10 reproducible experiments
├── Validation/                  # analytical checks
├── Benchmarks/                  # method comparison helper
└── ...
scripts/                         # showcase & validation entry points
test/runtests.jl                 # comprehensive tests
configs/                         # TOML examples
docs/                            # theory & user guides
```

---

## Design Choices & Limitations

- **No heavy SciML dependency in the core path.** Analytical models + pure-Julia Euler paths keep the package lightweight and precompilation-friendly. Full DifferentialEquations.jl / SciMLSensitivity.jl integration is a natural extension; the solver and adjoint interfaces are already structured for it.
- **Reverse-mode** currently uses ForwardDiff under the hood (exact for the scalar objectives used here). The `ReverseMode` type and `compute_gradient` dispatch exist so an Enzyme or Zygote backend can be dropped in without changing call sites.
- **Optimizer** is projected gradient descent with adaptive step size. It is sufficient for the reliability studies; BFGS/L-BFGS via Optimization.jl can be added when desired.
- Stochastic paths (OU, GBM, Heston) use controlled RNGs (`StableRNGs` / `Random.seed!`) for reproducibility. Differentiation of pathwise estimators is demonstrated on closed-form moments rather than full pathwise AD through every step.

These are deliberate engineering trade-offs that keep the package **installable, testable, and scientifically meaningful** out of the box.

---

## Citation

```bibtex
@software{Khondaker2026DifferentiableMarkets,
  author  = {Khondaker, Nabil},
  title   = {DifferentiableMarkets: Differentiable Numerical Methods for Financial-Model Calibration},
  year    = {2026},
  version = {0.1.0}
}
```

MIT License — see `LICENSE`.

---

*The central result of DifferentiableMarkets is not that gradients can be obtained, but that their reliability can be measured.*
