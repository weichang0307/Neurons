# Hierarchical Continuous-Time Predictive Coding Network (`neurons`)

Two-level continuous-time dynamical system trained fully online with detached local predictive-coding losses.

## Architecture

- **Layer 1 dynamics**: `dx1/dt = f1(x1, u(t))` (unconstrained MLP vector field)
- **Layer 2 dynamics**: `dx2/dt = f2(x2, x1_prev.detach())` (causal by default; optional simultaneous mode)
- **Top-down predictors**:
  - `g1(x1(t))` predicts `u(t + dt)`
  - `g2(x2(t))` predicts `x1(t).detach()`
- **Local losses**:
  - `e1 = MSE(g1(x1(t)), u(t + dt))`
  - `e2 = MSE(g2(x2(t)), x1(t).detach())`
- **Online learning**: Local detached truncated BPTT (`K = 5`) per layer with independent optimizers, built on a pluggable `OnlineLearner` interface for future `iPC` / `e-prop` learners.

## Quick Start

Run tests:
```bash
pytest -v tests/
```

Run Benchmark 1 (regime-switching sine wave):
```bash
MPLCONFIGDIR=/tmp/matplotlib python3 scripts/run_regime_sine.py --steps-per-regime 300 --num-regimes 24 --k 5 --seed 42
```
