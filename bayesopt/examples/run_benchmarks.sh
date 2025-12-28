#!/bin/bash
# script to run multiple benchmarks with different configurations

# Create results directory if it doesn't exist
mkdir -p results

# Output file
OUTPUT_FILE="results/benchmark_results_$(date +%Y%m%d_%H%M%S).csv"

echo "Starting Bayesian Optimization benchmarks..."
echo "Results will be saved to $OUTPUT_FILE"

# Run with different initial points
for init in 5 10 15 20; do
    echo "Running with $init initial points..."
    go run /optimisation/bayesopt/examples/branin_benchmark.go -init $init -iter 30 -kappa 2.5 -runs 5 -csv $OUTPUT_FILE
done

# Run with different kappa values (exploration weight)
for kappa in 1.0 2.5 5.0 10.0; do
    echo "Running with kappa=$kappa..."
    go run /optimisation/bayesopt/examples/branin_benchmark.go -init 10 -iter 30 -kappa $kappa -runs 5 -csv $OUTPUT_FILE
done

# Run with different iteration counts
for iter in 10 20 30 50; do
    echo "Running with $iter iterations..."
    go run /optimisation/bayesopt/examples/branin_benchmark.go -init 10 -iter $iter -kappa 2.5 -runs 5 -csv $OUTPUT_FILE
done

echo "All benchmarks complete!"
echo "Results saved to $OUTPUT_FILE"

