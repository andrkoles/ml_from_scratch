import numpy as np


def append_ones_column(X):
    """
    Appends a column of 1s to a NumPy array. An utility
    function useful for ML tasks.
    """
    repeats = X.shape[0]
    return np.column_stack((X, np.repeat(1, repeats)))
