import numpy as np


def create_appointment_matrix():
    """Create a 2D matrix representing hospital appointment data."""
    return np.array([
        [25, 30, 45],
        [35, 40, 50],
        [28, 32, 42]
    ], dtype=float)


def calculate_dot_product(vector_a, vector_b):
    """Calculate the dot product of two one-dimensional vectors."""
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Inputs must be one-dimensional vectors.")

    if a.shape != b.shape:
        raise ValueError("Both vectors must have the same length.")

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Vectors must contain only finite numbers.")

    return np.dot(a, b)


def transform_appointment_matrix(matrix):
    """Apply a linear algebra transformation to a matrix."""
    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("Input must be a two-dimensional matrix.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain only finite numbers.")

    transformation = np.array([
        [1, 0, 0],
        [0, 0, -1],
        [0, 1, 0]
    ], dtype=float)

    if matrix.shape[1] != transformation.shape[0]:
        raise ValueError("Matrix dimensions are incompatible.")

    return matrix @ transformation


def calculate_department_totals(matrix):
    """Calculate column-wise totals using NumPy vectorization."""
    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("Input must be a two-dimensional matrix.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain only finite numbers.")

    return np.sum(matrix, axis=0)


def calculate_statistics(matrix):
    """Calculate average, minimum and maximum appointment values."""
    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError("Input must be a non-empty two-dimensional matrix.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain only finite numbers.")

    return {
        "average": float(np.mean(matrix)),
        "minimum": float(np.min(matrix)),
        "maximum": float(np.max(matrix))
    }
