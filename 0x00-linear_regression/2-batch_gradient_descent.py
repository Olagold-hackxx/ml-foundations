#!/usr/bin/env python3
import numpy as np

cost_fn = __import__('1-cost_gradient').mse_cost
gradient_fn = __import__('1-cost_gradient').mse_gradient

def batch_gradient_descent(X, y, alpha=0.01, iterations=1000, theta0=None):
    """
    Performs batch gradient descent to optimize the parameters of a linear regression model.

    Args:
        X (numpy.ndarray): The input feature matrix of shape (m, n), where m is the number of samples and n is the number of features + 1 (for the bias term).
        y (numpy.ndarray): The target vector of shape (m, 1).
        alpha (float): The learning rate for gradient descent. Default is 0.01.
        iterations (int): The number of iterations to perform. Default is 1000.
        theta0 (numpy.ndarray): Initial parameter vector of shape (n, 1). If None, initializes to zeros.

    Returns:
        a tuple (theta, costs): theta of shape (n,) and costs, a numpy.ndarray of shape (iterations,) containing the cost at each iteration.
    """
    if theta0 is None:
        theta0 = np.zeros(X.shape[1])
    theta = theta0.copy()
    costs = np.zeros(iterations+1)
    
    for i in range(iterations):
        # Compute the gradient
        gradient = gradient_fn(X, y, theta)
        
        # Update the parameters
        theta -= alpha * gradient
        
        costs[i] = cost_fn(X, y, theta)
    
    return theta, costs
   # cost should decrease monotonically for a stable alpha
   