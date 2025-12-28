package gp

import (
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"
)

// GaussianProcess represents a GP model.
type GaussianProcess struct {
	Kernel Kernel
	X      [][]float64 // Training inputs
	Y      []float64   // Training outputs
	Noise  float64     // Noise variance added to the diagonal of the covariance matrix

	K         *mat.SymDense // Covariance matrix for training data
	choleskyL *mat.Cholesky // Cholesky factorisation of the covariance matrix
}

// New creates a new GaussianProcess with specified noise level and default RBF kernel
func New(noise float64) *GaussianProcess {
	// Create a default RBF kernel with reasonable parameters
	kernel := NewRBFKernel(1.0, 1.0)

	return &GaussianProcess{
		X:      make([][]float64, 0),
		Y:      make([]float64, 0),
		Noise:  noise,
		Kernel: kernel,
	}
}

// Fit fits the Gaussian Process model to the provided training data
// It computes the covariance matrix (K) with noise added on the diagonal and
// performs a Cholesky decomposition for numerical stability
func (gp *GaussianProcess) Fit(X [][]float64, Y []float64) error {
	if len(X) != len(Y) {
		return fmt.Errorf("Fit: number of training inputs (%d) and outputs (%d) must be equal", len(X), len(Y))
	}
	n := len(X)
	gp.X = X
	gp.Y = Y

	// Build the covariance matrix K of size n x n.
	// Use SymDense instead of Dense for symmetric matrices
	K := mat.NewSymDense(n, nil)
	for i := range n {
		for j := i; j < n; j++ { // Only compute upper triangle due to symmetry
			kVal := gp.Kernel.Compute(X[i], X[j])
			// Add the noise variance to the diagonal for numerical stability
			if i == j {
				kVal += gp.Noise
			}
			K.SetSym(i, j, kVal)
		}
	}
	gp.K = K

	// Perform Cholesky decomposition
	var chol mat.Cholesky
	if ok := chol.Factorize(K); !ok {
		return fmt.Errorf("Fit: covariance matrix is not positive definite")
	}
	gp.choleskyL = &chol
	return nil
}

// Predict returns the predicted mean and variance for a new input x
func (gp *GaussianProcess) Predict(x []float64) (float64, float64, error) {
	n := len(gp.X)
	// Compute the kernel vector between training inputs and x: kStar
	kStar := mat.NewVecDense(n, nil)
	for i := 0; i < n; i++ {
		kStar.SetVec(i, gp.Kernel.Compute(gp.X[i], x))
	}

	// Represent training outputs as a vector
	Yvec := mat.NewVecDense(n, gp.Y)

	// Solve K⁻¹ * Y using Cholesky: solve L * Lᵀ * alpha = Y
	alpha := mat.NewVecDense(n, nil)
	err := gp.choleskyL.SolveVecTo(alpha, Yvec) // Using SolveVecTo instead of SolveVec
	if err != nil {
		return 0, 0, fmt.Errorf("Predict: failed to solve linear system: %v", err)
	}

	// Predicted mean: kStarᵀ * alpha
	mean := mat.Dot(kStar, alpha)

	// Compute the variance:
	// variance = k(x, x) - kStarᵀ * (K⁻¹ * kStar)
	// First, solve for v: L * Lᵀ * v = kStar.
	v := mat.NewVecDense(n, nil)
	err = gp.choleskyL.SolveVecTo(v, kStar) // Using SolveVecTo instead of SolveVec
	if err != nil {
		return mean, 0, fmt.Errorf("Predict: failed to solve for variance: %v", err)
	}
	reduction := mat.Dot(kStar, v)
	kxx := gp.Kernel.Compute(x, x)
	variance := kxx - reduction

	// Ensure numerical stability
	if variance < 0 {
		variance = 0
	}

	return mean, variance, nil
}

// PredictBatch returns the predicted means and variances for a batch of input points
func (gp *GaussianProcess) PredictBatch(Xnew [][]float64) ([]float64, []float64, error) {
	n := len(gp.X)
	m := len(Xnew)
	means := make([]float64, m)
	variances := make([]float64, m)

	// Represent training outputs as a vector
	Yvec := mat.NewVecDense(n, gp.Y)

	// Precompute alpha = K⁻¹ * Y using Cholesky
	alpha := mat.NewVecDense(n, nil)
	err := gp.choleskyL.SolveVecTo(alpha, Yvec) // Using SolveVecTo instead of SolveVec
	if err != nil {
		return nil, nil, fmt.Errorf("PredictBatch: failed to solve for alpha: %v", err)
	}

	kStar := mat.NewVecDense(n, nil)
	v := mat.NewVecDense(n, nil)

	for idx, x := range Xnew {
		for i := 0; i < n; i++ {
			kStar.SetVec(i, gp.Kernel.Compute(gp.X[i], x))
		}

		means[idx] = mat.Dot(kStar, alpha)

		err = gp.choleskyL.SolveVecTo(v, kStar)
		if err != nil {
			return nil, nil, fmt.Errorf("PredictBatch: failed to solve for variance at index %d: %v", idx, err)
		}
		reduction := mat.Dot(kStar, v)
		kxx := gp.Kernel.Compute(x, x)
		variance := kxx - reduction
		if variance < 0 {
			variance = 0
		}
		variances[idx] = variance
	}

	return means, variances, nil
}

// LogLikelihood returns the marginal log-likelihood of the GP model
func (gp *GaussianProcess) LogLikelihood() (float64, error) {
	n := len(gp.Y)

	// Use the stored covariance matrix K
	if gp.K == nil {
		return math.Inf(-1), fmt.Errorf("LogLikelihood: model has not been fitted")
	}

	// Create Y vector
	yVec := mat.NewVecDense(n, gp.Y)

	// Solve for alpha = K⁻¹ * y using Cholesky
	alpha := mat.NewVecDense(n, nil)
	err := gp.choleskyL.SolveVecTo(alpha, yVec) // Using SolveVecTo instead of SolveVec
	if err != nil {
		return math.Inf(-1), fmt.Errorf("LogLikelihood: failed to solve for alpha: %v", err)
	}

	// Calculate log-determinant of K
	logDet := gp.choleskyL.LogDet()

	// Calculate yᵀK⁻¹y
	yKinvy := mat.Dot(yVec, alpha)

	// Marginal log-likelihood = -0.5 * (yᵀK⁻¹y + log|K| + n*log(2π))
	ll := -0.5 * (yKinvy + logDet + float64(n)*math.Log(2*math.Pi))
	return ll, nil
}
