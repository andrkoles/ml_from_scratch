import numpy as np


def train_test_split(X, y, train_size=0.75):
    """
    Performs a simple random train-test split.
    """

    # Number of instances.
    n_instances = X.shape[0]

    # Number of instances in the training set.
    n_train_instances = int(np.floor(train_size * n_instances))

    # Indices of training and test sets.
    train_idx = np.random.choice(n_instances, n_train_instances, replace=False)
    test_idx = np.setdiff1d(np.arange(n_instances), train_idx)

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
