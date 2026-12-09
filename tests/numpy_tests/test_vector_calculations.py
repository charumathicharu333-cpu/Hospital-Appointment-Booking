import numpy as np
import pytest

from src.numpy_operations.vector_calculations import (
    create_appointment_matrix,
    calculate_dot_product,
    transform_appointment_matrix,
    calculate_department_totals,
    calculate_statistics
)


def test_create_appointment_matrix():
    matrix = create_appointment_matrix()
    assert matrix.shape == (3, 3)


def test_dot_product():
    result = calculate_dot_product([2, 3, 4], [5, 6, 7])
    assert result == 56


def test_dot_product_invalid_length():
    with pytest.raises(ValueError):
        calculate_dot_product([1, 2], [1, 2, 3])


def test_dot_product_rejects_2d_arrays():
    with pytest.raises(ValueError):
        calculate_dot_product([[1, 2]], [[3, 4]])


def test_matrix_transformation():
    matrix = create_appointment_matrix()
    result = transform_appointment_matrix(matrix)
    assert result.shape == (3, 3)
    assert np.array_equal(result, matrix @ np.array([
        [1, 0, 0],
        [0, 0, -1],
        [0, 1, 0]
    ]))


def test_department_totals():
    matrix = np.array([[10, 20], [30, 40]])
    result = calculate_department_totals(matrix)
    assert np.array_equal(result, [40, 60])


def test_statistics():
    result = calculate_statistics(np.array([[10, 20], [30, 40]]))
    assert result["average"] == 25
    assert result["minimum"] == 10
    assert result["maximum"] == 40


def test_empty_matrix_rejected():
    with pytest.raises(ValueError):
        calculate_statistics(np.array([]))


def test_nan_values_rejected():
    with pytest.raises(ValueError):
        calculate_department_totals(np.array([[1, np.nan]]))


def test_incompatible_transformation_rejected():
    with pytest.raises(ValueError):
        transform_appointment_matrix(np.array([[1, 2]]))
