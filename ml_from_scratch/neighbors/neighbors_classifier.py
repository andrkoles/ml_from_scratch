from collections import Counter

import numpy as np


class KNeighborsClassifier:
    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors

    def __repr__(self):
        return f"KNeighborsClassifier(n_neighbors={self.n_neighbors!r})"

    def fit(self, X, y):
        """
        Fit the model.
        """
        self._X = X
        self._y = y

        return self

    def _predict_one(self, x_new):
        """
        Predict class for a single new instance.
        """
        X = self._X
        y = self._y

        distances = np.linalg.norm(X - x_new, axis=1, keepdims=True)
        labels = y[np.argsort(distances, axis=0).flatten()]
        counts = Counter(labels[: self.n_neighbors].flatten())
        (result, _), *_ = counts.most_common(n=1)
        return result

    def predict(self, X):
        """
        Predict class for multiple new instances.
        """
        return np.array([self._predict_one(i) for i in X])
