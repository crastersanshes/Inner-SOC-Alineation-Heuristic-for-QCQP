# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build and Run

```bash
# Compile
make

# Clean binary
make clean

# Run on an instance (LP format)
./solver_app <path/to/instance.lp>

# Example
./solver_app Instancias/prueba.lp
```

**Dependencies**: Gurobi 13.0.1 at `/opt/gurobi1301/linux64`, Eigen3 at `/usr/include/eigen3`, g++ with C++17.

The Makefile compiles `main.cpp` and `inner_approx.cpp` together in a single compilation unit; there is no separate object-file step.

## Architecture

This is a C++ heuristic solver for non-convex QCQP (Quadratically Constrained Quadratic Programming) problems. The core idea is a sequential inner approximation: replace each non-convex quadratic constraint with a locally valid Second-Order Cone (SOC) cut anchored at the current iterate, solve the resulting convex subproblem, and repeat.

### File roles

| File | Role |
|---|---|
| `config.h` | All algorithm hyperparameters (`optConfig` namespace): tolerances, gradient deflection parameters, stall patience |
| `structures.h` | Core data types and utility classes (see below) |
| `inner_approx.h` / `inner_approx.cpp` | Functions that build, solve, and roll back each convex subproblem |
| `main.cpp` | Top-level algorithm: preprocessing, auxiliary model for interior point, main iteration loop with gradient deflection |

### Key data types (`structures.h`)

- **`QuadraticObject`**: Stores all data for one quadratic expression (constraint or objective). Fields: raw `Q`, `b`, `c`; homogenized extended matrix `H`; spectral decomposition `H_pos`, `H_neg`; SOC factor `M_pos`.
- **`IterationResult`**: Output of one inner iteration — solution vector `s_iteration`, `objectiveValue`, and solver `solverStatus`.
- **`GurobiAnalyzer`**: Extracts `Q`, `b`, `c` from Gurobi expressions and builds the homogenized matrix `H` of size `(n+1)×(n+1)`.
- **`freeSetGenerator`**: Computes the gradient `∇f(s*) = H_neg·s / √(s⊤·H_neg·s)` used as the linearization direction for SOC cuts inside `applyInnerApproximation`.
- **`constraintProcessing`**: Classifies constraints as convex or non-convex via eigenvalue analysis; fills `H_pos`, `H_neg`, `M_pos`.
- **`auxModelBuilder`**: Modifies a copy of the model to maximize an interior-point slack variable `ν`, used to seed the first iterate.
- **`EvaluateObj`**: Evaluates the (homogenized) objective at a given `Eigen::VectorXd`.

### Algorithm flow (`main.cpp`)

1. **Preprocessing**: Load `.lp` file, classify the objective and each quadratic constraint as convex (PSD) or non-convex (indefinite) via `SelfAdjointEigenSolver`. Non-convex ones are stored in `processed`.
2. **Base convex model** (`getConvexModel`): Clone the original model, remove non-convex quadratic constraints, continuize integer/binary variables.
3. **Reference solve**: Optimize the original model with `NonConvex=2` to get a reference objective value for comparison. This is done before the inner loop, not as part of it.
4. **Interior-point seed**: Build an auxiliary model (`auxModelBuilder`) that maximizes a slack `ν` inside all quadratic constraints. The solution provides the first iterate `s_current` with `s(0)=1` (homogenization).
5. **Main loop** (`executeInnerIteration`): For each iteration, add temporary SOC cuts (`applyInnerApproximation`) for constraint non-convexity and an epigraph constraint (`applyEpigraphConstraint`) for objective non-convexity. Warm-start inner model variables from `s_current`. Solve, extract result, roll back temporary constraints, update `s_current`. Convergence is checked via `TOL_CONV_S` (relative spatial error) and `TOL_CONV_OBJ` (relative objective error).
6. **Infeasibility handling**: If the subproblem returns `GRB_INFEASIBLE`, the loop breaks immediately. Perturbation/backtracking is **not yet implemented** (marked as FASE 2 in the code).

### Homogenization convention

Variables in `Eigen::VectorXd` are always in the homogenized space: `s = [1; x]` with `s(0) = 1` always. The extended matrix `H` is `(n+1)×(n+1)` with `H(0,0)=c`, `H(0,1:)=b/2`, `H(1:,0)=b/2`, `H(1:,1:)=Q`. Index mapping: `vars[j-1]` in Gurobi corresponds to `s(j)` in Eigen.

### Instance format

Problems are in Gurobi LP format (`.lp`). The `Instancias/` directory contains test instances. All `.lp` files are gitignored.

### Tuning

All numerical tolerances live in `config.h` (`optConfig` namespace). Adjust there rather than in algorithm code. Current parameters:

| Constant | Value | Purpose |
|---|---|---|
| `TOL_ZERO` | 1e-9 | Arithmetic zero threshold (Eigen→Gurobi coefficient filtering) |
| `TOL_EIGENVALUE` | 1e-6 | PSD check: eigenvalue below this → non-convex |
| `TOL_SPECTRAL_SQRT` | 1e-5 | Filter near-zero entries in `M_pos` after spectral factorization |
| `TOL_FEASIBILITY` | 1e-6 | Geometric slack and interior-point activation checks |
| `TOL_INTERIOR_POINT` | 1e-4 | Minimum `ν` to consider a true interior point found |
| `TOL_CONV_S` | 1e-4 | Relative spatial convergence tolerance (`‖s_{k+1}−s_k‖ / max(1,‖s_k‖)`) |
| `TOL_CONV_OBJ` | 1e-5 | Relative objective convergence tolerance |
