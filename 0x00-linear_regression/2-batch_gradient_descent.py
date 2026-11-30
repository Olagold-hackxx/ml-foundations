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
        a tuple (theta, costs): theta of shape (n,), and costs, a numpy.ndarray of
        shape (iterations + 1,) holding the cost before the first update followed
        by the cost after each update.
    """
    if theta0 is None:
        theta0 = np.zeros(X.shape[1])
    theta = np.array(theta0, dtype=float)  # copies, so theta0 is never modified
    costs = np.zeros(iterations + 1)

    costs[0] = cost_fn(X, y, theta)

    for i in range(iterations):
        theta = theta - alpha * gradient_fn(X, y, theta)
        costs[i + 1] = cost_fn(X, y, theta)

    return theta, costs
