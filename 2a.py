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
z= norm.ppf(0.90)
lower = mu_post -z*std_post
upper = mu_post + z*std_post


fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(theta_array, mu_post)
ax.fill_between(theta_array, lower, upper, color= "lightblue", alpha = 0.5, label = r"90 $\%$ confidence interval")
ax.scatter(theta_eval,
            y_eval,
            color="red",
            zorder=3,
            label="Observations")
ax.plot(theta_array, mu_G, "--", label = "prior mean = 0.5")

ax.set_xlabel(r"$\theta$")
ax.set_ylabel(r"$Y(\theta$)")

ax.set_title("A plot of the climate model fit")
ax.grid(True)
ax.legend()

plt.tight_layout()
plt.show()



#2b


# We have a multivariate normal distribution with expected value mu_post (51-element vector) and variance std_post (51-element vector)

# We calculalte  P(Y(theta)<30).
prob = norm.cdf((0.30 - mu_post)/std_post)

print(prob)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(theta_array, prob)
ax.set_ylabel("Probability")
ax.set_xlabel(r"$\theta$")
ax.grid(True)
ax.legend()
plt.show()



