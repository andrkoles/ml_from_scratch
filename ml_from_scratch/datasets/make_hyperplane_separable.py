import numpy as np
from ml_from_scratch.utils import append_ones_column


def make_hyperplane_separable(
        n_samples=100, n_features=2,
):
    """
    Creates a random hyperplane separable dataset with two class labels. In case
    of two features the hyperplane is a straigh line.
    """

    # A hyperplane is defined by a weights vector.
    weights = np.random.randn(n_features + 1)
    normal_vector = weights[:n_features]
    bias = weights[-1]

    # Random point that does not lie on the hyperplane.
    while True:
        point = np.random.randint(0, 10, n_features)
        signed_value = normal_vector @ point + bias
        if signed_value != 0:
            break

    # Symmetric of the random point.
    symmetric = point - 2 * signed_value / (normal_vector @ normal_vector) * normal_vector      
    
    n_a = n_samples // 2
    n_b = n_samples - n_a

    # Create random clouds around the two points, by drawing samples from the
    # normal distribution.
    X_a = np.random.normal(loc=point, size=(n_a, n_features))
    X_b = np.random.normal(loc=symmetric, size=(n_b, n_features))
    
    dot_a = append_ones_column(X_a) @ weights
    dot_b = append_ones_column(X_b) @ weights

    # Assign class to each sample.
    y_a = np.where(dot_a > 0, 1, -1)
    y_b = np.where(dot_b > 0, 1, -1)

    X = np.concat([X_a, X_b])
    y = np.concat([y_a, y_b])

    return X, y
