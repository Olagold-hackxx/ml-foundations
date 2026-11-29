#!/usr/bin/env python3
import numpy as np

def normal_equations(X, y):
    """
    Computes the closed-form solution to linear regression using the normal equations.

    Args:
        X (numpy.ndarray): The input feature matrix of shape (m, n), where m is the number of samples and n is the number of features + 1 (for the bias term).
        y (numpy.ndarray): The target vector of shape (m, 1).
        
    Returns a numpy.ndarray of shape (n,) containing the optimal parameters (weights) for the linear regression model.
        
    """
    X_transpose = X.T
    a = np.linalg.solve(X_transpose @ X, X_transpose @ y)
    
    return a
