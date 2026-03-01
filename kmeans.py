import numpy as np
from numba import njit
from .base import BaseEstimator

@njit
def _euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2)**2))

@njit
def _get_distances(X, centroids):
    n_samples = X.shape[0]
    k = centroids.shape[0]
    distances = np.zeros((n_samples, k))
    for i in range(n_samples):
        for j in range(k):
            distances[i, j] = _euclidean_distance(X[i], centroids[j])
    return distances

@njit
def _assign_clusters(distances):
    n_samples = distances.shape[0]
    clusters = np.zeros(n_samples, dtype=np.int32)
    for i in range(n_samples):
        clusters[i] = np.argmin(distances[i])
    return clusters

@njit
def _update_centroids(X, clusters, k):
    n_features = X.shape[1]
    centroids = np.zeros((k, n_features))
    for i in range(k):
        mask = (clusters == i)
        if np.sum(mask) > 0:
            # Manual mean calculation for Numba compatibility with boolean masking
            count = 0
            sum_val = np.zeros(n_features)
            for j in range(len(X)):
                if clusters[j] == i:
                    sum_val += X[j]
                    count += 1
            centroids[i] = sum_val / count
    return centroids

@njit
def _kmeans_plus_plus(X, k):
    n_samples, n_features = X.shape
    centroids = np.zeros((k, n_features))
    
    # Randomly select the first centroid
    idx = np.random.randint(0, n_samples)
    centroids[0] = X[idx]
    
    for i in range(1, k):
        distances = np.zeros(n_samples)
        for j in range(n_samples):
            min_dist = np.inf
            for m in range(i):
                dist = _euclidean_distance(X[j], centroids[m])
                if dist < min_dist:
                    min_dist = dist
            distances[j] = min_dist**2
        
        probs = distances / np.sum(distances)
        # Numba-friendly random choice
        cumulative_probs = np.cumsum(probs)
        r = np.random.random()
        for j in range(n_samples):
            if r < cumulative_probs[j]:
                centroids[i] = X[j]
                break
    return centroids

class KMeans(BaseEstimator):
    def __init__(self, k=8, max_iter=300, tol=1e-4, init='k-means++'):
        super().__init__()
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.centroids = None

    def fit(self, X, y=None):
        X, _ = self._validate_data(X)
        n_samples, n_features = X.shape
        
        if self.init == 'k-means++':
            self.centroids = _kmeans_plus_plus(X, self.k)
        else: # random
            indices = np.random.choice(n_samples, self.k, replace=False)
            self.centroids = X[indices]
            
        for i in range(self.max_iter):
            old_centroids = self.centroids.copy()
            
            distances = _get_distances(X, self.centroids)
            clusters = _assign_clusters(distances)
            self.centroids = _update_centroids(X, clusters, self.k)
            
            # Check convergence
            diff = np.sqrt(np.sum((self.centroids - old_centroids)**2))
            if diff < self.tol:
                break
                
        self._is_fitted = True
        return self

    def predict(self, X):
        self._check_is_fitted()
        X = np.asarray(X)
        distances = _get_distances(X, self.centroids)
        return _assign_clusters(distances)

    def fit_predict(self, X, y=None):
        return self.fit(X).predict(X)
