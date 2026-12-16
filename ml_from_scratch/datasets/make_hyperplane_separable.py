import numpy as np
from ml_from_scratch.utils import append_ones_column


def make_hyperplane_separable(
        n_samples=100, 
        n_features=2,
        distance=3
    ):
    """
    Creates a hyperplane separable random dataset with two classes. In case of
    two features the hyperplane is a straight line. The dataset is generated
    around a point and its symmetric across the hyperplane. The distance of both
    points from the hyperplane is controlled by the distance argument.
    """

    # A hyperplane is defined by a weights vector.
    weights = np.random.randn(n_features + 1)
    normal_vector = weights[:n_features]

    # Random point that doesn't lie on the hyperplane and it's distance from the
    # hyperplane is `distance`.
    point = np.zeros(n_features)
    point[:n_features - 1] = np.random.randn(n_features - 1)

    w, bias = weights[:-1], weights[-1]
    point[-1] = (distance * np.linalg.norm(w) - np.dot(w[:-1], point[:-1]) - bias) / w[-1]

    # Symmetric of the random point.
    signed_distance = normal_vector @ point + bias
    symmetric = point - 2 * signed_distance / (normal_vector @ normal_vector) * normal_vector      
    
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
