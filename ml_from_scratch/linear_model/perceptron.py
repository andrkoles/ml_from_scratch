from ml_from_scratch.utils import append_ones_column

import numpy as np


class Perceptron:
    def __init__(self, learning_rate=1.0, max_iter=1_000):
        self.learning_rate = learning_rate
        self.max_iter = max_iter

    def _weights(self, X):
        """
        The weights vector is randomly initialized.
        """
        return np.random.randn(X.shape[1])

    def __repr__(self):
        return (
            f"Perceptron(learning_rate={self.learning_rate!r}, "
            f"max_iter={self.max_iter!r})"
        )

    def fit(self, X, y):
        """
        Fit the model. It is assumed that the two classes are encoded
        as 1 and -1.
        """
        X = append_ones_column(X)

        n_instances = X.shape[0]
        self.history = []
        self.w = self._weights(X)
        self.history.append(self.w.copy())

        # Number of epochs. Passes over the entire training dataset.
        self.n_epochs = 0

        for _ in range(self.max_iter):
            self.n_epochs += 1

            for i in range(n_instances):
                if np.sum(self.w * X[i, :], axis=-1) > 0 and y[i] == -1:
                    self.w = self.w - self.learning_rate * X[i, :]
                elif np.sum(self.w * X[i, :], axis=-1) <= 0 and y[i] == 1:
                    self.w = self.w + self.learning_rate * X[i, :]

                if np.any(self.history[-1] != self.w):
                    self.history.append(self.w.copy())

            # Loss is calculated at the end of each epoch.
            self.loss = np.sum(np.maximum(0, -y * np.sum(X * self.w, axis=-1)))

            # If loss is zero immediately after an epoch, fitting is terminated.
            if self.loss == 0:
                break

        # In case loss is not zero after the end of fitting, user is notified.
        if self.loss != 0:
            print("Separating hyperplane not found.")

    def _predict_single(self, X):
        """
        Prediction for a single new observation.
        """
        if np.sum(self.w * X, axis=-1) > 0:
            return 1
        else:
            return -1

    def predict(self, X):
        """
        Prediction for multiple of observations.
        """
        X = append_ones_column(X)

        return np.array([self._predict_single(elem) for elem in X])
