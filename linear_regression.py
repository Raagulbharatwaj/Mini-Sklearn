import numpy as np
from numba import njit
from .base import BaseEstimator

@njit
def _gradient_descent(X, y, weights, lr, n_iter, l1_ratio, l2_ratio):
    n_samples, n_features = X.shape
    for _ in range(n_iter):
        y_pred = X @ weights
        error = y_pred - y
        gradient = (X.T @ error) / n_samples
        
        # Regularization
        if l1_ratio > 0:
            gradient += l1_ratio * np.sign(weights)
        if l2_ratio > 0:
            gradient += l2_ratio * weights
            
        weights -= lr * gradient
    return weights

@njit
def _solve_normal_equation(X, y, l2_ratio):
    n_features = X.shape[1]
    identity = np.eye(n_features)
    # Ridge regularization in normal equation: (X^T X + lambda I)^-1 X^T y
    A = X.T @ X + l2_ratio * identity
    b = X.T @ y
    return np.linalg.solve(A, b)

class LinearRegressor(BaseEstimator):
    """Linear Regression model with Gradient Descent or Normal Equation."""
    
    def __init__(self, lr=0.01, n_iter=1000, solver='gd', l1_ratio=0.0, l2_ratio=0.0, fit_intercept=True):
        super().__init__()
        self.lr = lr
        self.n_iter = n_iter
        self.solver = solver
        self.l1_ratio = l1_ratio
        self.l2_ratio = l2_ratio
        self.fit_intercept = fit_intercept
        self.weights = None

    def fit(self, X, y):
        X, y = self._validate_data(X, y)
        
        if self.fit_intercept:
            X = np.hstack([np.ones((X.shape[0], 1)), X])
            
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        
        if self.solver == 'gd':
            self.weights = _gradient_descent(X, y, self.weights, self.lr, self.n_iter, self.l1_ratio, self.l2_ratio)
        elif self.solver == 'normal':
            if self.l1_ratio > 0:
                raise ValueError("L1 regularization is not supported with 'normal' solver. Use 'gd'.")
            self.weights = _solve_normal_equation(X, y, self.l2_ratio)
        else:
            raise ValueError(f"Unknown solver: {self.solver}")
            
        self._is_fitted = True
        return self

    def predict(self, X):
        self._check_is_fitted()
        X = np.asarray(X)
        if self.fit_intercept:
            X = np.hstack([np.ones((X.shape[0], 1)), X])
        return X @ self.weights

    @property
    def coef_(self):
        self._check_is_fitted()
        return self.weights[1:] if self.fit_intercept else self.weights

    @property
    def intercept_(self):
        self._check_is_fitted()
        return self.weights[0] if self.fit_intercept else 0.0
