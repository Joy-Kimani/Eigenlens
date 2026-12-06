import numpy as np


def calculate_covariance(data: list) -> np.ndarray:
    """
    Calculate the covariance matrix of a dataset.
    """

    X = np.array(data, dtype=float)

    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("Provide at least two observations")

    if not np.isfinite(X).all():
        raise ValueError("Data must contain finite numbers")

    return np.cov(X, rowvar=False)


def calculate_eigen(matrix: list) -> dict:
    """
    Calculate eigenvalues and eigenvectors
    of a symmetric matrix.
    """

    A = np.array(matrix, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square")

    if not np.isfinite(A).all():
        raise ValueError("Matrix must contain finite numbers")

    if not np.allclose(A, A.T):
        raise ValueError("Matrix must be symmetric")

    eigenvalues, eigenvectors = np.linalg.eigh(A)

    # Sort from largest eigenvalue to smallest
    indices = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[indices]
    eigenvectors = eigenvectors[:, indices]

    return {
        "eigenvalues": eigenvalues.tolist(),
        "eigenvectors": eigenvectors.tolist()
    }