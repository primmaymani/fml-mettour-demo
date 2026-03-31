"""K-means clustering implemented with NumPy only.

K-means groups retrieved artworks into thematic clusters by repeatedly assigning
points to the nearest centroid and updating centroids from cluster means. This
is appropriate here because we want a simple, transparent way to organize the
top search results into a few user-facing groups without relying on sklearn.
"""

from __future__ import annotations

import numpy as np


class KMeans:
    def __init__(self, k: int, max_iter: int = 100, tol: float = 1e-4, random_state: int = 42):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "KMeans":
        if X.ndim != 2:
            raise ValueError("X must have shape (N, D)")
        n_samples = X.shape[0]
        if n_samples == 0:
            raise ValueError("X must contain at least one sample")

        k = min(self.k, n_samples)
        rng = np.random.default_rng(self.random_state)
        initial_indices = rng.choice(n_samples, size=k, replace=False)
        centroids = X[initial_indices].copy()

        for _ in range(self.max_iter):
            labels = self._assign_clusters(X, centroids)
            new_centroids = centroids.copy()

            for cluster_idx in range(k):
                cluster_points = X[labels == cluster_idx]
                if len(cluster_points) == 0:
                    random_idx = rng.integers(0, n_samples)
                    new_centroids[cluster_idx] = X[random_idx]
                else:
                    new_centroids[cluster_idx] = cluster_points.mean(axis=0)

            shift = np.linalg.norm(new_centroids - centroids, axis=1).max()
            centroids = new_centroids
            if shift < self.tol:
                break

        self.centroids_ = centroids
        self.labels_ = self._assign_clusters(X, centroids)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise ValueError("Model must be fit before calling predict")
        if X.ndim != 2:
            raise ValueError("X must have shape (N, D)")
        return self._assign_clusters(X, self.centroids_)

    @staticmethod
    def _assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        return np.argmin(distances, axis=1)
