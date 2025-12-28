package gp

import (
	"math"
)

// Kernel interface for kernel functions that compute covariance between points
type Kernel interface {
	Compute(x1, x2 []float64) float64
}

// RBFKernel implements the Radial Basis Function (squared exponential) kernel
type RBFKernel struct {
	LengthScale float64
	Amplitude   float64
}

// Compute calculates the RBF kernel value between two points x1 and x2
func (rbf *RBFKernel) Compute(x1, x2 []float64) float64 {
	if len(x1) != len(x2) {
		panic("RBFKernel: input vectors must have the same dimensionality")
	}

	squaredDist := 0.0
	for i := range x1 {
		diff := x1[i] - x2[i]
		squaredDist += diff * diff
	}

	return rbf.Amplitude * math.Exp(-0.5*squaredDist/(rbf.LengthScale*rbf.LengthScale))
}

// NewRBFKernel creates a new RBF kernel
func NewRBFKernel(lengthScale, amplitude float64) *RBFKernel {
	return &RBFKernel{
		LengthScale: lengthScale,
		Amplitude:   amplitude,
	}
}
