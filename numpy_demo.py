import time
import numpy as np

from src.numpy_operations.vector_calculations import (
    create_appointment_matrix,
    calculate_dot_product,
    transform_appointment_matrix,
    calculate_department_totals,
    calculate_statistics
)

start_time = time.perf_counter()

print("HOSPITAL APPOINTMENT - NUMPY CALCULATIONS")
print("=" * 45)

matrix = create_appointment_matrix()

print("\n1. Appointment Matrix:")
print(matrix)

print("\n2. Dot Product:")
print(calculate_dot_product([2, 3, 4], [5, 6, 7]))

print("\n3. Linear Algebra Transformation:")
print(transform_appointment_matrix(matrix))

print("\n4. Department-wise Totals:")
print(calculate_department_totals(matrix))

print("\n5. Appointment Statistics:")
print(calculate_statistics(matrix))

end_time = time.perf_counter()

print("\n6. PERFORMANCE")
print("Execution time:", round(end_time - start_time, 6), "seconds")
