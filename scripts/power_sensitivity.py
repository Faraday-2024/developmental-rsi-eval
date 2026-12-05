"""Design sensitivity, not empirical model power. Standard library only."""
import argparse
from statistics import NormalDist
from math import sqrt

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[300, 600, 1200])
    parser.add_argument("--sd", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4])
    parser.add_argument("--target", type=float, default=0.02)
    args = parser.parse_args()
    if min(args.n) < 2 or min(args.sd) <= 0 or args.target <= 0:
        parser.error("n >= 2, sd > 0, target > 0 required")
    # Two two-sided comparisons, Bonferroni family alpha .05:
    z = NormalDist().inv_cdf(1 - .05 / 2 / 2)
    power_z = NormalDist().inv_cdf(.8)
    print("# Analytic design sensitivity (assumptions, not model results)\n")
    print("SD is the unknown SD of question-level paired Brier differences,")
    print("after pooling both models within each question. Two-sided normal")
    print("approximation; family alpha=.05, two comparisons, target power=.80.")
    print("Bootstrap intervals, non-normality and probability missingness can differ.\n")
    print("| Unique questions | Assumed paired SD | CI half-width | Approx. 80% MDE |")
    print("|---:|---:|---:|---:|")
    for n in args.n:
        for sd in args.sd:
            se = sd / sqrt(n)
            print(f"| {n} | {sd:.2f} | {z*se:.4f} | {(z+power_z)*se:.4f} |")
    print(f"\nTarget absolute Brier difference: {args.target:.3f}.")
    print("These assumptions do not change the frozen sample size or authorize more compute.")

if __name__ == "__main__":
    main()
