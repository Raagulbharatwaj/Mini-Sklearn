import numpy as np
from abc import ABC, abstractmethod

class BaseEstimator(ABC):
    """Base class for all estimators in ml_lib."""
    
    def __init__(self):
        self._is_fitted = False

    @abstractmethod
    def fit(self, X, y=None):
        """Fit the model according to the given training data."""
        pass

    @abstractmethod
    def predict(self, X):
        """Predict using the linear model."""
        pass

    def _check_is_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("This estimator instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")

    def _validate_data(self, X, y=None):
        X = np.asarray(X)
        if y is not None:
            y = np.asarray(y)
            if X.shape[0] != y.shape[0]:
                raise ValueError(f"Found input variables with inconsistent numbers of samples: [{X.shape[0]}, {y.shape[0]}]")
        return X, y
