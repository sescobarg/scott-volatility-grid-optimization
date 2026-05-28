# Computational Grid Optimization for Scott Stochastic Volatility Model

## Abstract

This repository presents a numerical-optimization research study for the valuation of European call options under the Scott stochastic volatility model. The work formulates the selection of the finite-difference computational grid as a discrete nonlinear optimization problem, where the objective is to reduce computational cost while preserving accuracy, stability and positivity of the explicit scheme.

The implementation applies coordinate descent with binary search over the spatial grid dimensions. The temporal grid is derived from the stability restriction of the explicit finite-difference method, reducing the original three-variable integer problem to a two-variable search over the asset-price and variance dimensions.

## Research Context

The repository is structured as a reproducible computational research artifact in numerical optimization and computational finance. It includes:

- A research paper in PDF format.
- A presentation deck summarizing the methodology and results.
- A Python implementation of the optimization algorithm.
- Documentation for running and extending the experiment.

## Problem Statement

The project studies the following discrete optimization problem:

```text
minimize      Nt * Ns * Nv

subject to    |F_delta(0, S0, V0) - F_ref(0, S0, V0)| <= epsilon
              stability condition for the explicit finite-difference scheme
              positivity of the numerical solution
              Nt, Ns, Nv are natural numbers
```

Where:

- `Ns` is the number of subintervals in the asset-price dimension.
- `Nv` is the number of subintervals in the variance dimension.
- `Nt` is the number of temporal steps.
- `F_ref` is a reference solution computed on a fine grid.
- `epsilon` is the admissible absolute pricing error.

The stability condition gives a lower bound for `Nt`, allowing:

```text
Nt = ceil(T * (Vmax * Ns^2 + delta^2 * Nv^2 / Vmax))
```

This transforms the search into an integer optimization problem over `(Ns, Nv)`.

## Methodology

The numerical pipeline is:

1. Define the Scott stochastic volatility model parameters.
2. Derive the risk-neutral parameters.
3. Solve the European call option pricing PDE using an explicit finite-difference scheme.
4. Compute a reference price on a fine grid.
5. Evaluate candidate grids under error, stability and positivity constraints.
6. Apply coordinate descent:
   - Binary search over `Ns` with fixed `Nv`.
   - Binary search over `Nv` with fixed `Ns`.
7. Compare optimized cost against the baseline grid.
8. Generate convergence and surface visualizations.

## Repository Structure

```text
.
|-- docs/
|   |-- paper-optimizacion-malla-scott.pdf
|   `-- presentacion-optimizacion.pdf
|-- src/
|   `-- optimizacion_descenso_coordinado.py
|-- CITATION.cff
|-- LICENSE
|-- README.md
`-- requirements.txt
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the Experiment

```bash
python src/optimizacion_descenso_coordinado.py
```

On Windows terminals that do not use UTF-8 by default, set the output encoding first:

```powershell
$env:PYTHONIOENCODING = "utf-8"
python src\optimizacion_descenso_coordinado.py
```

For non-interactive or headless environments, the plotting backend can be set with:

```bash
MPLBACKEND=Agg python src/optimizacion_descenso_coordinado.py
```

The script prints:

- Model and option parameters.
- Reference finite-difference price.
- Coordinate-descent iterations.
- Optimal grid dimensions.
- Pricing error and computational cost.
- Cost reduction compared with the baseline grid.

It also generates:

```text
resultados_optimizacion_scott.png
```

## Main Files

- `src/optimizacion_descenso_coordinado.py`: numerical implementation, finite-difference solver, stability verification, binary search and coordinate descent.
- `docs/paper-optimizacion-malla-scott.pdf`: research paper with formal motivation, mathematical formulation and analysis.
- `docs/presentacion-optimizacion.pdf`: presentation slides summarizing the model, algorithm and computational results.

## Scientific Reference

The implementation is based on the explicit finite-difference approach discussed in:

Marin-Sanchez et al. (2025). *Valuation of European call options for the Scott's stochastic volatility model: An explicit finite difference scheme*. Mathematics and Computers in Simulation, 236, 411-425.

## Scope

This repository is intended for research, reproducibility and technical reference. It is not financial advice and should not be used as a production-grade derivatives pricing engine without independent validation, calibration and risk review.

## Authors

- Alejandro Navarro Torres
- Felipe Ortega Pérez
- Sebastián Escobar García
- Cristhian David Montoya Zambrano

## License

The source code is released under the MIT License. The research documents are included for reference and citation of the study.
