'''Python script to visualise benchmark results'''

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys

def main():
    if len(sys.argv) < 2:
        print("Usage: python analyse_results.py <csv_file>")
        return
    
    csv_file = sys.argv[1]

    try:
        # Load data
        df = pd.read_csv(csv_file)
        print(f"Loaded {len(df)} benchmark results")
        
        # Summary statistics
        print("\nSummary Statistics:")
        print(df[['InitPoints', 'Iterations', 'Kappa', 'BestY', 'TrueMinDiff', 'TrueMinDist', 'DurationMs']].describe())
        
        # Create figure directory
        import os
        os.makedirs('figures', exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams.update({'font.size': 12})
        
        # Plot 1: Effect of initial points on optimization quality
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='InitPoints', y='TrueMinDiff', data=df)
        plt.title('Effect of Initial Points on Optimization Quality')
        plt.xlabel('Number of Initial Points')
        plt.ylabel('Difference from True Minimum')
        plt.tight_layout()
        plt.savefig('figures/init_points_quality.png')
        
        # Plot 2: Effect of kappa on optimization quality
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='Kappa', y='TrueMinDiff', data=df)
        plt.title('Effect of Kappa (Exploration Parameter) on Optimization Quality')
        plt.xlabel('Kappa Value')
        plt.ylabel('Difference from True Minimum')
        plt.tight_layout()
        plt.savefig('figures/kappa_quality.png')
        
        # Plot 3: Effect of iterations on optimization quality
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='Iterations', y='TrueMinDiff', data=df)
        plt.title('Effect of Iterations on Optimization Quality')
        plt.xlabel('Number of Iterations')
        plt.ylabel('Difference from True Minimum')
        plt.tight_layout()
        plt.savefig('figures/iterations_quality.png')
        
        # Plot 4: Tradeoff between quality and computation time
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x='DurationMs', y='TrueMinDiff', hue='InitPoints', size='Iterations', data=df, sizes=(50, 200))
        plt.title('Tradeoff: Optimization Quality vs Computation Time')
        plt.xlabel('Computation Time (ms)')
        plt.ylabel('Difference from True Minimum')
        plt.tight_layout()
        plt.savefig('figures/quality_vs_time.png')
        
        # Plot 5: Distribution of solutions in parameter space
        plt.figure(figsize=(10, 8))
        known_minima = [(-3.14159, 12.275), (3.14159, 2.275), (9.42478, 2.475)]
        
        # Plot the known minima
        x_min = [p[0] for p in known_minima]
        y_min = [p[1] for p in known_minima]
        plt.scatter(x_min, y_min, color='red', marker='*', s=200, label='Known Minima')
        
        # Plot the found solutions
        plt.scatter(df['BestX1'], df['BestX2'], alpha=0.6, c=df['TrueMinDiff'], cmap='viridis')
        plt.colorbar(label='Difference from True Minimum')
        
        plt.title('Distribution of Solutions in Parameter Space')
        plt.xlabel('X1')
        plt.ylabel('X2')
        plt.xlim(-5, 10)
        plt.ylim(0, 15)
        plt.legend()
        plt.tight_layout()
        # plt.savefig('figures/parameter_space_distribution.png')
        plt.show()
        
        print("\nAnalysis complete! Visualization figures saved to 'figures/' directory.")
        
    except Exception as e:
        print(f"Error analyzing results: {e}")

if __name__ == "__main__":
    main()