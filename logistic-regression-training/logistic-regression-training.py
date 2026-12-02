import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    n, m = X.shape
    w = np.zeros(m)
    b = 0.0
    for i in range(0, steps):
        p = _sigmoid(X@w + b)
        L = (-1/n)*np.sum(y*np.log(p) + (1-y)*np.log(1-p))

        dw = (X.T@(p-y))/n # 4,1 * 4
        db = np.sum(p-y)/n

        w -= dw*lr
        b -= db*lr
    return (w, b)