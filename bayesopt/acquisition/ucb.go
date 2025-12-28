package acquisition

import "fmt"

// AcquisitionFunction is an interface for different acquisition functions
type AcquisitionFunction interface {
	Evaluate(mean, std float64) float64
	BatchEvaluate(means, stds []float64) []float64
}

// UCBFunction implements the Upper Confidence Bound acquisition function
type UCBFunction struct {
	Kappa float64 // Exploration-exploitation trade-off parameter
}

// Evaluate calculates the UCB value for the given mean and standard deviation
func (u *UCBFunction) Evaluate(mean, std float64) float64 {
	if std < 0 {
		fmt.Printf("UCB: standard deviation cannot be negative: %f", std)
		return mean + u.Kappa
	}
	return mean + u.Kappa*std
}

// UCB is a standalone function in case we need it for easier access
func UCB(mean, std, kappa float64) float64 {
	if std < 0 {
		fmt.Printf("UCB: standard deviation cannot be negative: %f", std)
		return mean + kappa
	}
	return mean + kappa*std
}

func (u *UCBFunction) BatchEvaluate(means, stds []float64) []float64 {
	if len(means) != len(stds) {
		panic("UCB: means and stds must have the same length")
	}
	acqValues := make([]float64, len(means))
	for i := range means {
		if stds[i] < 0 {
			panic("UCB: standard deviation cannot be negative")
		}
		acqValues[i] = means[i] + u.Kappa*stds[i]
	}
	return acqValues
}
