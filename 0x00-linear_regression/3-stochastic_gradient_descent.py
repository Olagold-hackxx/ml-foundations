#!/usr/bin/env python3
import numpy as np

cost_fn = __import__('1-cost_gradient').mse_cost


def stochastic_gradient_descent(X, y, alpha=0.01, epochs=10, seed=0, theta0=None):
    """
    Performs stochastic gradient descent to optimize the parameters of a linear regression model.

    Args:
        X (numpy.ndarray): The input feature matrix of shape (m, n), where m is the number of samples and n is the number of features + 1 (for the bias term).
        y (numpy.ndarray): The target vector of shape (m, 1).
        alpha (float): The learning rate for gradient descent. Default is 0.01.
        epochs (int): The number of epochs to perform. Default is 10.
        seed (int): Random seed for reproducibility. Default is 0.
        theta0 (numpy.ndarray): Initial parameter vector of shape (n, 1). If None, initializes to zeros.
        
    Returns: (theta, costs) where costs has shape (epochs + 1,): costs[0] is the cost before any updates, and costs[i] is the cost after epoch i.
    """
    if theta0 is None:
        theta0 = np.zeros(X.shape[1])
    theta = np.array(theta0, dtype=float)  # copies, so theta0 is never modified
    costs = np.zeros(epochs + 1)
    
    costs[0] = cost_fn(X, y, theta)
    
    rng = np.random.default_rng(seed)
   
    
    for i in range(epochs):
        indices = rng.permutation(X.shape[0])
        for j in indices:
            theta = theta - alpha * (X[j] @ theta - y[j]) * X[j]
        costs[i + 1] = cost_fn(X, y, theta)
    
    return theta, costs
