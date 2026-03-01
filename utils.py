import numpy as np
from numba import njit

def train_test_split(X, y, test_size=0.2, random_state=None):
    """Split arrays or matrices into random train and test subsets."""
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = X.shape[0]
    n_test = int(n_samples * test_size)
    shuffled_indices = np.random.permutation(n_samples)
    
    test_indices = shuffled_indices[:n_test]
    train_indices = shuffled_indices[n_test:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance."""
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

@njit
def mse(y_true, y_pred):
    """Mean squared error regression loss."""
    return np.mean((y_true - y_pred)**2)

@njit
def r2_score(y_true, y_pred):
    """R^2 (coefficient of determination) regression score function."""
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - (ss_res / ss_tot)

@njit
def accuracy_score(y_true, y_pred):
    """Accuracy classification score."""
    return np.mean(y_true == y_pred)

@njit
def gini_impurity(y):
    """Calculate Gini impurity for a set of labels."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return 1.0 - np.sum(probs**2)
