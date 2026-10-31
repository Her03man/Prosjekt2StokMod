import numpy as np
import matplotlib.pyplot as plt
# import random
from scipy.stats import norm

# Oppgave 2a)

             #Albedo, fit
albedo_fit = np.array([ [0.30, 0.50], 
                        [0.35, 0.32],
                        [0.39, 0.40],
                        [0.41, 0.35],
                        [0.45, 0.60]])

theta_eval = np.array(albedo_fit[:,0])
y_eval = np.array(albedo_fit[:,1])

EY_theta = 0.5
VarY_theta = 0.5**2

theta_array = np.linspace(0.25, 0.50, 51)

mu_G = np.full(51, EY_theta)    # Mean vector for grid point (51)
mu_E = np.full(5, EY_theta)     # Mean vector for evaluation points (5)


# The given correlation formula
def Corr(theta1, theta2):
    return (1 + 15* abs(theta1-theta2))* np.exp(-15* abs(theta1 -theta2))


# Covarianse = varriance * corelation
def Cov(theta1, theta2):
    return VarY_theta * Corr(theta1, theta2)


# Makes the covariance matrix needed.
def Cov_matrix(theta_a, theta_b):
    m = len(theta_a)
    n = len(theta_b)
    K = np.zeros((m, n))

    for i in range(m):
        for j in range(n):
            K[i, j] = Cov(theta_a[i], theta_b[j])
    return K

# E for evaluation points
# G for grid points
K_EE = Cov_matrix(theta_eval, theta_eval)     # Variance between data points
K_GG = Cov_matrix(theta_array, theta_array)   # Cariance between grid points
K_GE = Cov_matrix(theta_array, theta_eval)    # Cross variance
K_EG = K_GE.T                                 # Takes the transpose


# Posterior mean for all gridpoints
mu_post = mu_G + K_GE @ np.linalg.inv(K_EE) @ (y_eval - mu_E) 

# Posterior variance for all gridpoints
K_post = K_GG - K_GE @ np.linalg.inv(K_EE) @ K_EG

# standard deviation
std_post = np.sqrt(np.diag(K_post))



# 95% confidence interval
z= norm.ppf(0.95)
lower = mu_post -z*std_post
upper = mu_post + z*std_post

