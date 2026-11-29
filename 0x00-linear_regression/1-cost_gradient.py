#!/usr/bin/env python3
import numpy as np

def mse_cost(X, y, theta):
    """
    Computes the Mean Squared Error (MSE) cost for linear regression.

    Args:
        X (numpy.ndarray): The input feature matrix of shape (m, n), where m is the number of samples and n is the number of features + 1 (for the bias term).
        y (numpy.ndarray): The target vector of shape (m, 1).
        theta (numpy.ndarray): The parameter vector of shape (n, 1) containing the weights for the linear regression model.
    Returns:
        float: The computed MSE cost value.
    """
    cost = 1/2 * np.mean((X @ theta - y) ** 2)
    return cost



def mse_gradient(X, y, theta):
    """
    Computes the gradient of the Mean Squared Error (MSE) cost function for linear regression.

    Args:
        X (numpy.ndarray): The input feature matrix of shape (m, n), where m is the number of samples and n is the number of features + 1 (for the bias term).
        y (numpy.ndarray): The target vector of shape (m, 1).
        theta (numpy.ndarray): The parameter vector of shape (n, 1) containing the weights for the linear regression model.
    Returns:
        numpy.ndarray: The gradient vector of shape (n, 1) containing the partial derivatives of the MSE cost function with respect to each parameter in theta.
    """
    loss = X @ theta - y
    gradient = 1/len(y) * X.T @ loss
    return gradient
