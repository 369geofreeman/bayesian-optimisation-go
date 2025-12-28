package main

import (
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"runtime"
	"time"

	"optimiser/bayesopt"
)

// BraninFunction implements the Branin-Hoo benchmark function
// Domain: x1 ∈ [-5, 10], x2 ∈ [0, 15]
// Global minima: (-π, 12.275), (π, 2.275), (9.42478, 2.475)
// Global minimum value: 0.397887
func BraninFunction(x []float64) float64 {
	a := 1.0
	b := 5.1 / (4 * math.Pi * math.Pi)
	c := 5.0 / math.Pi
	r := 6.0
	s := 10.0
	t := 1.0 / (8.0 * math.Pi)

	x1 := x[0]
	x2 := x[1]

	term1 := a * math.Pow(x2-b*x1*x1+c*x1-r, 2)
	term2 := s * (1 - t) * math.Cos(x1)

	return term1 + term2 + s
}

// KnownGlobalMinima returns the known global minima of the Branin function
func KnownGlobalMinima() [][]float64 {
	return [][]float64{
		{-math.Pi, 12.275},
		{math.Pi, 2.275},
		{9.42478, 2.475},
	}
}

// KnownMinValue returns the known minimum value of the Branin function
func KnownMinValue() float64 {
	return 0.397887
}

// MinDistance calculates the Euclidean distance to the closest known minimum
func MinDistance(x []float64, minima [][]float64) float64 {
	minDist := math.Inf(1)

	for _, m := range minima {
		dist := 0.0
		for i := range x {
			dist += math.Pow(x[i]-m[i], 2)
		}
		dist = math.Sqrt(dist)

		if dist < minDist {
			minDist = dist
		}
	}

	return minDist
}

// RunOptimisation runs the optimisation with the given configuration
func RunOptimisation(config bayesopt.BayesOptConfig, verbose bool) ([]float64, float64, error, time.Duration) {
	startTime := time.Now()

	optimiser, err := bayesopt.NewBayesOptimiser(config, BraninFunction)
	if err != nil {
		return nil, 0, err, 0
	}

	bestX, bestY, err := optimiser.Optimise()
	if err != nil {
		return nil, 0, err, 0
	}

	duration := time.Since(startTime)
	return bestX, bestY, nil, duration
}

func main() {
	// CLI flags
	seedPtr := flag.Int64("seed", 42, "Random seed for initialization")
	initPointsPtr := flag.Int("init", 10, "Number of initial random points")
	iterationsPtr := flag.Int("iter", 30, "Number of optimisation iterations")
	kappaPtr := flag.Float64("kappa", 2.5, "UCB kappa parameter (exploration weight)")
	acqFuncPtr := flag.String("acq", "ucb", "Acquisition function (ucb)")
	noisePtr := flag.Float64("noise", 1e-6, "GP noise parameter")
	lengthScalePtr := flag.Float64("ls", 1.0, "RBF kernel length scale")
	amplitudePtr := flag.Float64("amp", 1.0, "RBF kernel amplitude")
	verbosePtr := flag.Bool("verbose", false, "Verbose output")
	csvPtr := flag.String("csv", "", "CSV file to append results")
	runsPtr := flag.Int("runs", 1, "Number of runs with different seeds")

	flag.Parse()

	// Configure optimisation
	config := bayesopt.BayesOptConfig{
		InitialPoints:       *initPointsPtr,
		Iterations:          *iterationsPtr,
		AcquisitionFunction: *acqFuncPtr,
		Kappa:               *kappaPtr,
		Bounds: [][]float64{
			{-5.0, 10.0}, // x1 bounds
			{0.0, 15.0},  // x2 bounds
		},
		Noise: *noisePtr,
		Seed:  *seedPtr,
	}

	// Set up the kernel (ensure GP uses this kernel)
	kernelParams := map[string]float64{
		"lengthScale": *lengthScalePtr,
		"amplitude":   *amplitudePtr,
	}
	config.KernelParams = kernelParams

	// Print configuration
	fmt.Println("Branin Function Benchmark")
	fmt.Println("========================")
	fmt.Printf("Initial Points: %d\n", config.InitialPoints)
	fmt.Printf("Iterations: %d\n", config.Iterations)
	fmt.Printf("Acquisition Function: %s\n", config.AcquisitionFunction)
	fmt.Printf("Kappa: %.2f\n", config.Kappa)
	fmt.Printf("Noise: %.6f\n", config.Noise)
	fmt.Printf("RBF Length Scale: %.2f\n", *lengthScalePtr)
	fmt.Printf("RBF Amplitude: %.2f\n", *amplitudePtr)
	fmt.Printf("Number of runs: %d\n", *runsPtr)
	fmt.Println("========================")

	// Known global minima
	knownMinima := KnownGlobalMinima()
	knownMin := KnownMinValue()

	// Setup CSV output if requested
	var csvFile *os.File
	var err error

	if *csvPtr != "" {
		csvExists := false
		if _, err := os.Stat(*csvPtr); err == nil {
			csvExists = true
		}

		csvFile, err = os.OpenFile(*csvPtr, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
		if err != nil {
			log.Fatalf("Failed to open CSV file: %v", err)
		}
		defer csvFile.Close()

		// Write header if new file
		if !csvExists {
			header := "Run,Seed,InitPoints,Iterations,AcqFunc,Kappa,Noise,LengthScale,Amplitude,BestX1,BestX2,BestY,TrueMinDist,TrueMinDiff,DurationMs,GoVersion\n"
			if _, err := csvFile.WriteString(header); err != nil {
				log.Fatalf("Failed to write CSV header: %v", err)
			}
		}
	}

	// Run multiple optimisations
	for run := 0; run < *runsPtr; run++ {
		runSeed := *seedPtr + int64(run)
		config.Seed = runSeed

		if *verbosePtr {
			fmt.Printf("\nRun %d/%d (Seed: %d)\n", run+1, *runsPtr, runSeed)
		}

		bestX, bestY, optErr, duration := RunOptimisation(config, *verbosePtr)
		if optErr != nil {
			log.Fatalf("Optimisation failed: %v", optErr)
		}

		// Calculate distance to closest known minimum
		minDist := MinDistance(bestX, knownMinima)
		minDiff := math.Abs(bestY - knownMin)

		// Print results
		fmt.Printf("\nRun %d/%d Results (Seed: %d):\n", run+1, *runsPtr, runSeed)
		fmt.Printf("Best position found: [%.6f, %.6f]\n", bestX[0], bestX[1])
		fmt.Printf("Best value found: %.6f\n", bestY)
		fmt.Printf("Known minimum value: %.6f\n", knownMin)
		fmt.Printf("Difference from known minimum: %.6f\n", minDiff)
		fmt.Printf("Distance to closest known minimum: %.6f\n", minDist)
		fmt.Printf("Duration: %v\n", duration)

		// Write to CSV
		if *csvPtr != "" {
			csvLine := fmt.Sprintf("%d,%d,%d,%d,%s,%.2f,%.6f,%.2f,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%s\n",
				run+1, runSeed, config.InitialPoints, config.Iterations, config.AcquisitionFunction,
				config.Kappa, config.Noise, *lengthScalePtr, *amplitudePtr, bestX[0], bestX[1], bestY,
				minDist, minDiff, duration.Milliseconds(), runtime.Version())

			if _, err := csvFile.WriteString(csvLine); err != nil {
				log.Fatalf("Failed to write to CSV: %v", err)
			}
		}
	}

	fmt.Println("\nBenchmark complete!")
}
