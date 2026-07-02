"""Show KMeans vs GMM on three datasets that break KMeans' assumptions.

Usage:
    python main.py            # ARI table + kmeans_vs_gmm.png
    python main.py --no-plot  # table only
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare import fit_both, soft_assignment_demo
from datasets import ALL_DATASETS, unequal_variance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    results = []
    print(f"{'dataset':<34} {'KMeans ARI':>11} {'GMM ARI':>9}")
    print("-" * 58)
    for make in ALL_DATASETS:
        X, y, name = make()
        res = fit_both(X, y)
        results.append((X, y, name, res))
        print(f"{name:<34} {res['kmeans_ari']:>11.3f} {res['gmm_ari']:>9.3f}")

    # Soft assignment: a point just past the midline between a wide cluster
    # (centered at x=0, std=2.5) and a tight one (x=6, std=0.6).
    X, y, _ = unequal_variance()
    res = fit_both(X, y)
    print()
    print("Hard vs soft assignment near the boundary:")
    print("  " + soft_assignment_demo(res["gmm"], res["kmeans"], [3.4, 0.0]))
    print()
    print("KMeans assigns by distance alone, so anything right of the midline")
    print("goes to the tight cluster. The GMM has learned each cluster's")
    print("covariance, so the wide cluster keeps a real claim on that point.")

    if not args.no_plot:
        fig, axes = plt.subplots(2, len(results), figsize=(5 * len(results), 8))
        for col, (X, y, name, res) in enumerate(results):
            for row, (labels, title) in enumerate(
                    [(res["kmeans_labels"], "KMeans"), (res["gmm_labels"], "GMM")]):
                ax = axes[row][col]
                ax.scatter(X[:, 0], X[:, 1], c=labels, s=6, cmap="viridis")
                ax.set_title(f"{title}: {name}", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle("KMeans (top) vs Gaussian Mixture Model (bottom)")
        fig.tight_layout()
        fig.savefig("kmeans_vs_gmm.png", dpi=150)
        print("\nsaved kmeans_vs_gmm.png")


if __name__ == "__main__":
    main()
