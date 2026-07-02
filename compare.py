"""Fit KMeans and a Gaussian Mixture Model on the same data and score both."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def fit_both(X: np.ndarray, y_true: np.ndarray, seed: int = 0) -> dict:
    """Fit both models with the true number of clusters; return labels + ARI."""
    k = len(np.unique(y_true))

    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    km_labels = km.fit_predict(X)

    gmm = GaussianMixture(n_components=k, covariance_type="full",
                          n_init=5, random_state=seed)
    gmm_labels = gmm.fit_predict(X)

    return {
        "kmeans_labels": km_labels,
        "gmm_labels": gmm_labels,
        "kmeans_ari": adjusted_rand_score(y_true, km_labels),
        "gmm_ari": adjusted_rand_score(y_true, gmm_labels),
        "gmm": gmm,
        "kmeans": km,
    }


def soft_assignment_demo(gmm: GaussianMixture, km: KMeans, point) -> str:
    """Contrast GMM's probabilistic membership with KMeans' hard assignment."""
    point = np.asarray(point, dtype=float).reshape(1, -1)
    probs = gmm.predict_proba(point)[0]
    hard = int(km.predict(point)[0])
    prob_txt = ", ".join(f"P(cluster {i}) = {p:.2f}" for i, p in enumerate(probs))
    return (f"point {point[0].tolist()}: KMeans says cluster {hard} (all-or-nothing); "
            f"GMM says {prob_txt}")
