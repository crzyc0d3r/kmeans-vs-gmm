"""Synthetic 2-D datasets that expose KMeans' three blind spots.

Each generator returns (X, true_labels, name). The three cases map to the
three assumptions KMeans bakes in:

1. anisotropic     -> KMeans assumes globular (circular) clusters
2. unequal_variance-> KMeans ignores cluster spread (pure distance to centroid)
3. unequal_size    -> KMeans tends to split big clusters to balance sizes
"""

import numpy as np
from sklearn.datasets import make_blobs


def anisotropic(n: int = 600, seed: int = 0):
    """Generate three elongated (linearly transformed) blobs."""
    X, y = make_blobs(n_samples=n, centers=3, random_state=seed)
    transform = np.array([[0.6, -0.6], [-0.4, 0.8]])
    return X @ transform, y, "anisotropic (oval clusters)"


def unequal_variance(n: int = 600, seed: int = 1):
    """Generate a wide cluster next to a tight one.

    A point slightly past the midline still plausibly belongs to the wide
    cluster, but distance-only assignment hands it to the tight one.
    """
    X, y = make_blobs(n_samples=n, centers=[[0.0, 0.0], [6.0, 0.0]],
                      cluster_std=[2.5, 0.6], random_state=seed)
    return X, y, "unequal variance (wide vs tight)"


def unequal_size(seed: int = 2):
    """Generate a 500-point cluster next to a 50-point cluster."""
    rng = np.random.default_rng(seed)
    big = rng.normal([0.0, 0.0], 1.2, size=(500, 2))
    small = rng.normal([5.0, 3.0], 0.8, size=(50, 2))
    X = np.vstack([big, small])
    y = np.array([0] * 500 + [1] * 50)
    return X, y, "unequal size (500 vs 50 points)"


ALL_DATASETS = (anisotropic, unequal_variance, unequal_size)
