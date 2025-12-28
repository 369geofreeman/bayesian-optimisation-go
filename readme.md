# Experimental Bayesian Optimisation for PDE Coefficients

A highly experimental implimentation of Bayesian Optimisation for parameter tuning. Used to optimise the coefficients of a PDE in the context of a market-making simulation.

PnL is used in the examples below, but it's designed to be used to objectify against forward looking results of a tuned risk model (γ).

---

## Objective Function

The objective function should:

- Accept PDE coefficients as inputs (e.g., `alpha`, `zeta`)
- Run a market-making simulation using these parameters on historical Limit Order Book (LOB) data
- Return a scalar value to optimise (use **negative PnL** for minimisation)

```go
func mmObjective(params []float64) float64 {
    alpha := params[0]
    VolMultiplier := params[1]

    pnl := runMarketMakingSim(alpha, VolMultiplier)

    // Return negative PnL for minimisation
    return -pnl
}
```

## Configure

Set up the optimiser with exploration and exploitation trade-offs:

```go
config := bayesopt.BayesOptConfig{
    InitialPoints: 10,
    Iterations: 40,
    AcquisitionFunction: "ucb",
    Kappa: 2.5,
    Bounds: [][2]float64{
        {0.0, 1.0},  // Alpha bounds
        {1.0, 20.0}, // zeta bounds
    },
    Noise: 0.1,
    Seed: 42,
}

optimiser, err := bayesopt.NewBayesOptimiser(config, marketMakingObjective)
if err != nil {
    log.Fatalf("Failed to create optimiser: %v", err)
}
```

---

## Run

```go
bestParams, bestPnL, err := optimiser.Optimise()
if err != nil {
    log.Fatalf("Optimization failed: %v", err)
}

fmt.Printf("Best parameters found: Alpha = %.4f, Zeta = %.4f\n", bestParams[0], bestParams[1])
fmt.Printf("Expected PnL: %.2f\n", -bestPnL)
```

---
