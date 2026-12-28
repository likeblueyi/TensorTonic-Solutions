import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    col_sum,row_sum=len(A[0]),len(A)
    return np.array([[A[row][col] for row in range(row_sum)] for col in range(col_sum)])
