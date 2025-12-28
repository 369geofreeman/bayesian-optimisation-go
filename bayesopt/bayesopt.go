package bayesopt

import (
	"errors"
	"fmt"
	"log"
	"math"
	"math/rand"
	"optimiser/bayesopt/acquisition"
	"optimiser/bayesopt/gp"
)

// BayesOptConfig contains all tunable configuration options.
type BayesOptConfig struct {
	InitialPoints       int
	Iterations          int
	AcquisitionFunction string  // "ucb", "ei", etc.
	Kappa               float64 // 1 local | 10 global
	Bounds              [][]float64
	Noise               float64
	Seed                int64
	KernelParams        map[string]float64 // Parameters for the kernel function
}

// BayesOptimiser manages the optimisation process.
type BayesOptimiser struct {
	config      BayesOptConfig
	rng         *rand.Rand
	objective   func([]float64) float64
	X           [][]float64
	Y           []float64
	gp          *gp.GaussianProcess
	acquisition acquisition.AcquisitionFunction
	bestX       []float64
	bestY       float64
}

// NewBayesOptimiser creates a new optimiser with the given config and objective function.
func NewBayesOptimiser(config BayesOptConfig, objective func([]float64) float64) (*BayesOptimiser, error) {
	if len(config.Bounds) == 0 {
		return nil, errors.New("bounds must be specified")
	}

	src := rand.NewSource(config.Seed)
	rng := rand.New(src)

	var acq acquisition.AcquisitionFunction
	// Currently only supports `UCB` but using switch for additional future aquisitions
	switch config.AcquisitionFunction {
	case "ucb":
		acq = &acquisition.UCBFunction{Kappa: config.Kappa}
	default:
		return nil, fmt.Errorf("unsupported acquisition function: %s", config.AcquisitionFunction)
	}

	optimiser := &BayesOptimiser{
		config:      config,
		rng:         rng,
		objective:   objective,
		acquisition: acq,
		X:           make([][]float64, 0),
		Y:           make([]float64, 0),
		bestY:       math.Inf(1), // Initialize to positive infinity for minimisation
	}

	return optimiser, nil
}

// Optimise runs the full Bayesian Optimisation process and returns the best parameters found.
func (bo *BayesOptimiser) Optimise() ([]float64, float64, error) {
	// Initial random sampling
	for i := range bo.config.InitialPoints {
		x := bo.sampleRandom()
		y := bo.objective(x)
		bo.X = append(bo.X, x)
		bo.Y = append(bo.Y, y)

		if i == 0 || y < bo.bestY {
			bo.bestY = y
			bo.bestX = make([]float64, len(x))
			copy(bo.bestX, x)
		}
	}

	for iter := range bo.config.Iterations {
		// Create and configure GP model
		bo.gp = gp.New(bo.config.Noise)

		// Set kernel parameters if provided
		if bo.config.KernelParams != nil {
			lengthScale := bo.config.KernelParams["lengthScale"]
			amplitude := bo.config.KernelParams["amplitude"]
			if lengthScale > 0 && amplitude > 0 {
				kernel := gp.NewRBFKernel(lengthScale, amplitude)
				bo.gp.Kernel = kernel
			}
		}

		// Fit GP model
		if err := bo.gp.Fit(bo.X, bo.Y); err != nil {
			return nil, 0, fmt.Errorf("GP fit failed: %v", err)
		}

		// Maximize acquisition function
		nextX := bo.maximiseAcquisition()

		// Evaluate
		nextY := bo.objective(nextX)

		// Update data
		bo.X = append(bo.X, nextX)
		bo.Y = append(bo.Y, nextY)

		if nextY < bo.bestY {
			bo.bestY = nextY
			bo.bestX = make([]float64, len(nextX))
			copy(bo.bestX, nextX)
		}

		log.Printf("[BayesOpt] Iteration %d: y=%.5f, x=%v\n", iter+1, nextY, nextX)
	}

	return bo.bestX, bo.bestY, nil
}

// sampleRandom generates a random vector within the bounds
func (bo *BayesOptimiser) sampleRandom() []float64 {
	x := make([]float64, len(bo.config.Bounds))
	for i, b := range bo.config.Bounds {
		x[i] = b[0] + bo.rng.Float64()*(b[1]-b[0])
	}
	return x
}

// maximiseAcquisition performs brute-force maximization over acquisition function.
func (bo *BayesOptimiser) maximiseAcquisition() []float64 {
	numCandidates := 1000
	candidates := make([][]float64, 0, numCandidates)

	for i := 0; i < numCandidates; i++ {
		candidates = append(candidates, bo.sampleRandom())
	}

	means, variances, err := bo.gp.PredictBatch(candidates)
	if err != nil {
		log.Printf("Warning: batch prediction failed: %v", err)
		return bo.sampleRandom()
	}

	scores := bo.acquisition.BatchEvaluate(means, variances)

	bestScore := math.Inf(-1)
	var bestX []float64

	for i, score := range scores {
		if score > bestScore {
			bestScore = score
			bestX = make([]float64, len(candidates[i]))
			copy(bestX, candidates[i])
		}
	}

	return bestX
}

/*
bayesopt/
├── gp/             // Gaussian Process
│   ├── gp.go
│   └── kernel.go
├── acquisition/
│   └── ucb.go
├── optimiser/      // The main optimisation loop and candidate selection
│   └── optimiser.go
├── examples/       // Example usage. TODO: expand for Ginkgo tests
│   └── main.go
└── bayesopt.go
*/
