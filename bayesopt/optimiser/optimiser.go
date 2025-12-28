package optimiser

import (
	"fmt"
	"log"
	"math"
	"math/rand"
	"optimiser/bayesopt/acquisition"
	"optimiser/bayesopt/gp"
	"sync"
	"time"
)

// ObjectiveFunc - function we want to optimise
// returns the objective value and error
type ObjectiveFunc func(params []float64) (float64, error)

// OptimisationResult represents the result of the optimisation process.
type OptimisationResult struct {
	BestParams  []float64     // Best parameters found
	BestValue   float64       // Best objective value found
	AllParams   [][]float64   // All evaluated parameters
	AllValues   []float64     // All evaluated objective values
	Iterations  int           // Number of iterations performed
	Converged   bool          // Whether optimisation converged before max iterations
	ElapsedTime time.Duration // Total duration of optimisation
}

// Optimiser holds configuration and state
type Optimiser struct {
	Dim          int           // Dimensionality of the parameter space.
	LowerBound   []float64     // Lower bounds for each parameter.
	UpperBound   []float64     // Upper bounds for each parameter.
	MaxIter      int           // Maximum number of iterations.
	InitSamples  int           // Number of initial random samples.
	Kappa        float64       // Exploration parameter for the UCB acquisition function.
	GPNoise      float64       // Noise level for the GP.
	Tolerance    float64       // Convergence tolerance
	Objective    ObjectiveFunc // The objective function to optimise.
	ParallelEval bool          // Whether to evaluate candidates in parallel
	Verbose      bool          // Whether to log progress information
	rnd          *rand.Rand

	// GP model instance.
	GP *gp.GaussianProcess
}

// OptimiserOption - function that configures an Optimiser.
type OptimiserOption func(*Optimiser)

func WithVerbose(verbose bool) OptimiserOption {
	return func(o *Optimiser) {
		o.Verbose = verbose
	}
}

// WithParallelEval sets parallel evaluation flag.
func WithParallelEval(parallel bool) OptimiserOption {
	return func(o *Optimiser) {
		o.ParallelEval = parallel
	}
}

// WithTolerance sets convergence tolerance.
func WithTolerance(tolerance float64) OptimiserOption {
	return func(o *Optimiser) {
		o.Tolerance = tolerance
	}
}

// NewOptimiser returns a new Optimiser instance.
// The 'kernel' parameter is used to initialise the Gaussian Process model.
func NewOptimiser(dim int, lowerBound, upperBound []float64, maxIter, initSamples int,
	kappa, gpNoise float64, obj ObjectiveFunc, kernel gp.Kernel,
	rng *rand.Rand,
	opts ...OptimiserOption) *Optimiser {
	opt := &Optimiser{
		Dim:         dim,
		LowerBound:  lowerBound,
		UpperBound:  upperBound,
		MaxIter:     maxIter,
		InitSamples: initSamples,
		Kappa:       kappa,
		GPNoise:     gpNoise,
		Tolerance:   1e-6, // Default convergence tolerance
		Objective:   obj,
		rnd:         rng,
		GP: &gp.GaussianProcess{
			Kernel: kernel,
			Noise:  gpNoise,
		},
	}

	// Apply all provided options
	for _, option := range opts {
		option(opt)
	}

	return opt
}

// sampleRandom returns a random point uniformly sampled from the defined bounds
func (opt *Optimiser) sampleRandom() []float64 {
	point := make([]float64, opt.Dim)
	for i := 0; i < opt.Dim; i++ {
		point[i] = opt.LowerBound[i] + opt.rnd.Float64()*(opt.UpperBound[i]-opt.LowerBound[i])
	}
	return point
}

// latinHypercubeSample generates points using Latin Hypercube Sampling
// which provides better coverage of the parameter space than uniform random sampling.
func (opt *Optimiser) latinHypercubeSample(n int) [][]float64 {
	// Initialise the result
	result := make([][]float64, n)
	for i := range result {
		result[i] = make([]float64, opt.Dim)
	}

	// For each dimension
	for d := 0; d < opt.Dim; d++ {
		// Create permutation
		perm := opt.rnd.Perm(n)

		// Fill in samples
		for i := 0; i < n; i++ {
			// Calculate position in the stratum
			u := (float64(perm[i]) + opt.rnd.Float64()) / float64(n)

			// Scale to bounds
			result[i][d] = opt.LowerBound[d] + u*(opt.UpperBound[d]-opt.LowerBound[d])
		}
	}

	return result
}

// evaluateCandidates evaluates acquisition function for multiple candidates
// and returns the one with the highest acquisition value.
func (opt *Optimiser) evaluateCandidates(candidates [][]float64) ([]float64, error) {
	bestAcq := -math.MaxFloat64
	var bestX []float64

	if !opt.ParallelEval {
		// Sequential evaluation
		for _, candidate := range candidates {
			mean, variance, err := opt.GP.Predict(candidate)
			if err != nil {
				return nil, fmt.Errorf("prediction error: %v", err)
			}
			std := math.Sqrt(variance)
			// For minimisation, we can define acquisition as -mean + kappa * std.
			acq := acquisition.UCB(-mean, std, opt.Kappa)
			if acq > bestAcq {
				bestAcq = acq
				bestX = candidate
			}
		}
	} else {
		// Parallel evaluation
		type result struct {
			x   []float64
			acq float64
			err error
		}

		results := make(chan result, len(candidates))
		var wg sync.WaitGroup

		for _, candidate := range candidates {
			wg.Add(1)
			go func(x []float64) {
				defer wg.Done()
				mean, variance, err := opt.GP.Predict(x)
				if err != nil {
					results <- result{err: err}
					return
				}
				std := math.Sqrt(variance)
				acq := acquisition.UCB(-mean, std, opt.Kappa)
				results <- result{x: x, acq: acq}
			}(candidate)
		}

		// Close results channel when all goroutines complete
		go func() {
			wg.Wait()
			close(results)
		}()

		// Process results
		for r := range results {
			if r.err != nil {
				return nil, fmt.Errorf("parallel prediction error: %v", r.err)
			}
			if r.acq > bestAcq {
				bestAcq = r.acq
				bestX = r.x
			}
		}
	}

	return bestX, nil
}

// randomSampleAcquisition optimises the acquisition function via random sampling.
func (opt *Optimiser) randomSampleAcquisition(numCandidates int) ([]float64, error) {
	// Generate random candidates
	candidates := make([][]float64, numCandidates)
	for i := 0; i < numCandidates; i++ {
		candidates[i] = opt.sampleRandom()
	}

	return opt.evaluateCandidates(candidates)
}

// optimiseAcquisition optimises the acquisition function.
// This implementation uses random sampling, but could be extended with more
// sophisticated optimisation techniques.
func (opt *Optimiser) optimiseAcquisition() ([]float64, error) {
	return opt.randomSampleAcquisition(1000)
}

// Optimise runs the Bayesian optimisation loop and returns the best found parameter set and its objective value.
// The method assumes a minimisation objective and uses the acquisition function: -mean + kappa * std.
func (opt *Optimiser) Optimise() (*OptimisationResult, error) {
	startTime := time.Now()

	var X [][]float64
	var Y []float64

	// Initialise with Latin Hypercube Sampling
	initialPoints := opt.latinHypercubeSample(opt.InitSamples)
	for _, x := range initialPoints {
		y, err := opt.Objective(x)
		if err != nil {
			return nil, fmt.Errorf("initial sampling error: %v", err)
		}
		X = append(X, x)
		Y = append(Y, y)
	}

	bestX := X[0]
	bestY := Y[0]
	for i, y := range Y {
		if y < bestY {
			bestY = y
			bestX = X[i]
		}
	}

	// Store previous best value for convergence checking
	previousBestY := bestY
	converged := false
	actualIterations := opt.MaxIter

	// Main optimisation loop
	for iter := 0; iter < opt.MaxIter; iter++ {
		if opt.Verbose {
			fmt.Printf("Iteration %d/%d, current best: %.6f\n", iter+1, opt.MaxIter, bestY)
		}

		// Fit/update the GP model with current data
		if err := opt.GP.Fit(X, Y); err != nil {
			return nil, fmt.Errorf("iteration %d: GP fit error: %v", iter, err)
		}

		// Optimise the acquisition function
		nextX, err := opt.optimiseAcquisition()
		if err != nil {
			return nil, fmt.Errorf("iteration %d: acquisition optimisation error: %v", iter, err)
		}

		// Evaluate the objective function at the candidate point
		yNext, err := opt.Objective(nextX)
		if err != nil {
			return nil, fmt.Errorf("iteration %d: objective evaluation error: %v", iter, err)
		}

		// Update the dataset
		X = append(X, nextX)
		Y = append(Y, yNext)

		// Update best found parameters if improved
		if yNext < bestY {
			previousBestY = bestY
			bestY = yNext
			bestX = make([]float64, len(nextX))
			copy(bestX, nextX)

		}

		// Check for convergence
		if iter > 3 && math.Abs(previousBestY-bestY) < opt.Tolerance {
			if opt.Verbose {
				fmt.Printf("Converged after %d iterations\n", iter+1)
			}
			converged = true
			actualIterations = iter + 1
			break
		}

		// Update previous best value for next iteration
		previousBestY = bestY
	}

	elapsedTime := time.Since(startTime)

	if opt.Verbose {
		fmt.Printf("Optimisation completed in %v\n", elapsedTime)
		fmt.Printf("Best value found: %.6f\n", bestY)
	}

	if len(bestX) == 0 {
		log.Println("WARNING: bestX is empty at the end of Optimise()")
	}

	return &OptimisationResult{
		BestParams:  bestX,
		BestValue:   bestY,
		AllParams:   X,
		AllValues:   Y,
		Iterations:  actualIterations,
		Converged:   converged,
		ElapsedTime: elapsedTime,
	}, nil
}
