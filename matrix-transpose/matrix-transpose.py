import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    if A== [] or A == None:
        return []
    A_T = np.ndarray(shape=(len(A[0]), len(A)))
    for i in range(0, len(A[0])): # str
        for j in range(0, len(A)): # col
            A_T[i, j] = A[j][i]
    return A_T
        
