import numpy as np
from numba import njit
from .base import BaseEstimator

@njit
def _gini_impurity(y):
    if len(y) == 0:
        return 0.0
    # Numba-friendly unique counts
    unique_labels = np.unique(y)
    probs_sum = 0.0
    for label in unique_labels:
        count = 0
        for val in y:
            if val == label:
                count += 1
        prob = count / len(y)
        probs_sum += prob**2
    return 1.0 - probs_sum

@njit
def _mse(y):
    if len(y) == 0:
        return 0.0
    mean = np.mean(y)
    return np.mean((y - mean)**2)

@njit
def _find_best_split(X, y, n_features, criterion_type):
    best_gain = -1.0
    split_idx, split_thresh = -1, -1.0
    
    for feature_idx in range(n_features):
        X_column = X[:, feature_idx]
        thresholds = np.unique(X_column)
        
        for threshold in thresholds:
            left_mask = X_column <= threshold
            right_mask = X_column > threshold
            
            if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                continue
            
            y_left, y_right = y[left_mask], y[right_mask]
            
            if criterion_type == 0: # Gini
                parent_loss = _gini_impurity(y)
                left_loss = _gini_impurity(y_left)
                right_loss = _gini_impurity(y_right)
            else: # MSE
                parent_loss = _mse(y)
                left_loss = _mse(y_left)
                right_loss = _mse(y_right)
                
            n = len(y)
            n_l, n_r = len(y_left), len(y_right)
            gain = parent_loss - (n_l / n * left_loss + n_r / n * right_loss)
            
            if gain > best_gain:
                best_gain = gain
                split_idx = feature_idx
                split_thresh = threshold
                
    return split_idx, split_thresh, best_gain

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None

class DecisionTree(BaseEstimator):
    def __init__(self, min_samples_split=2, max_depth=100, n_features=None, criterion='gini'):
        super().__init__()
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.criterion = criterion
        self.root = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X, y = self._validate_data(X, y)
        self.n_features = X.shape[1] if not self.n_features else min(X.shape[1], self.n_features)
        self.feature_importances_ = np.zeros(X.shape[1])
        self.root = self._grow_tree(X, y)
        self._is_fitted = True
        
        # Normalize feature importances
        total_importance = np.sum(self.feature_importances_)
        if total_importance > 0:
            self.feature_importances_ /= total_importance
        return self

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        # Check stopping criteria
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y) if self.criterion == 'gini' else np.mean(y)
            return Node(value=leaf_value)

        criterion_type = 0 if self.criterion == 'gini' else 1
        best_feat, best_thresh, best_gain = _find_best_split(X, y, n_feats, criterion_type)

        if best_gain <= 0:
            leaf_value = self._most_common_label(y) if self.criterion == 'gini' else np.mean(y)
            return Node(value=leaf_value)

        # Update feature importance
        self.feature_importances_[best_feat] += best_gain * len(y)

        left_idxs = X[:, best_feat] <= best_thresh
        right_idxs = X[:, best_feat] > best_thresh
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)
        return Node(best_feat, best_thresh, left, right)

    def predict(self, X):
        self._check_is_fitted()
        X = np.asarray(X)
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def _most_common_label(self, y):
        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]
