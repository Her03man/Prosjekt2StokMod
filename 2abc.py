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

#Evaluation points.
theta_eval = np.array(albedo_fit[:,0])
y_eval = np.array(albedo_fit[:,1])

# Prior expected value and variance
EY_theta = 0.5
VarY_theta = 0.5**2

# Grid points
theta_array = np.linspace(0.25, 0.50, 51)

mu_G = np.full(51, EY_theta)    # Mean vector for grid point (51)
mu_E = np.full(5, EY_theta)     # Mean vector for evaluation points (5)


# The given correlation formula
# This is a Radial basis function (RBF) Kernel which give high correlation in nearby points.
def Corr(theta1, theta2):
    return (1 + 15* abs(theta1-theta2))* np.exp(-15* abs(theta1 -theta2))


# Covariance = variance * correlation
def Cov(theta1, theta2):
    return VarY_theta * Corr(theta1, theta2)


# Makes the covariance matrix needed for computing poterior mean and variance.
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
K_EE = Cov_matrix(theta_eval, theta_eval)     # Covariance between evaluation points
K_GG = Cov_matrix(theta_array, theta_array)   # Covariance between grid points
K_GE = Cov_matrix(theta_array, theta_eval)    # Cross variance
K_EG = K_GE.T                                 # Takes the transpose


# Posterior mean for all grid points
mu_post = mu_G + K_GE @ np.linalg.inv(K_EE) @ (y_eval - mu_E) 

# Covariance matrix for all grid points
K_post = K_GG - K_GE @ np.linalg.inv(K_EE) @ K_EG

# Posterior variance
# I get very small or negative variance near the evalution points, which gives problems in the square root.
# I solve this by setting a lower bound.
var_post = np.maximum(np.diag(K_post), 1e-20)    

# Posterior standard deviation
std_post = np.sqrt(var_post)



# 90% prediction interval. Need to use the 95% percentile.
z= norm.ppf(0.95)
lower = mu_post -z*std_post
upper = mu_post + z*std_post


# Plotting the posterior mean  together with the 90% prediction interval.
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(theta_array, mu_post, label = "posterior mean")
ax.fill_between(theta_array, lower, upper, color= "lightblue", alpha = 0.5, label = r"90 $\%$ prediction interval")
ax.scatter(theta_eval,
            y_eval,
            color="red",
            zorder=3,
            label="Observations")
ax.plot(theta_array, mu_G, "--", label = "prior mean")

ax.set_xlabel(r"Parameter $\theta$")
ax.set_ylabel(r"Fit $y(\theta$)")

# ax.set_title(r"Posterior distribution of y($\theta$) after 5 observations")
ax.grid(True)
ax.legend()

plt.savefig("output/2a.pdf", bbox_inches="tight")
plt.tight_layout()
plt.show()



#2b


# We have a multivariate normal distribution with posterior expected value mu_post (51-element vector) and posterior variance std_post (51-element vector)
# We calculalte  P(Y(theta)<30), using the cumulative distribution function.
prob = norm.cdf((0.30 - mu_post)/std_post)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(theta_array, prob, label = r"$P(Y(\theta) \leq 0.3)$")
ax.scatter(theta_eval, np.zeros_like(theta_eval), color = "r" ,label = "Observations")
ax.set_ylabel("Posterior probability")
ax.set_xlabel(r"Parameter $\theta$")
# ax.set_title(r"Posterior probability of reaching the threshold  $Y( \theta ) < 0.3$")
ax.grid(True)

ax.legend()
plt.savefig("output/2b.pdf", bbox_inches="tight")
plt.show()





# 2c)
# Herewe can reuse most of the code from above. We just have to add the 6th evaluation point,
# and make sure that the mean vector has length 6.

albedo_fit = np.array([ [0.30, 0.50], 
                        [0.35, 0.32],
                        [0.39, 0.40],
                        [0.41, 0.35],
                        [0.45, 0.60],
                        [0.33, 0.40]])  # Added the last point

theta_eval = np.array(albedo_fit[:,0])
y_eval = np.array(albedo_fit[:,1])

mu_E = np.full(6, EY_theta)     # Prior mean vector for evaluation points (5)



# E for evaluation points
# G for grid points
K_EE = Cov_matrix(theta_eval, theta_eval)     # Covariance between evaluation points
K_GG = Cov_matrix(theta_array, theta_array)   # Covariance between grid points
K_GE = Cov_matrix(theta_array, theta_eval)    # Cross variance
K_EG = K_GE.T    

# Posterior mean for all grid points
mu_post = mu_G + K_GE @ np.linalg.inv(K_EE) @ (y_eval - mu_E) 

# Posterior variance for all gridpoints
K_post = K_GG - K_GE @ np.linalg.inv(K_EE) @ K_EG

# Posterior variance of the posterior
var_post = np.maximum(np.diag(K_post), 1e-20)

# Posterior standard deviation
std_post = np.sqrt(var_post)

# 90% prediction interval
z= norm.ppf(0.90)
lower = mu_post -z*std_post
upper = mu_post + z*std_post

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(theta_array, mu_post, label = "posterior mean")
ax.fill_between(theta_array, lower, upper, color= "lightblue", alpha = 0.5, label = r"90 $\%$ prediction interval")
ax.scatter(theta_eval,
            y_eval,
            color="red",
            zorder=3,
            label="Observations")
ax.plot(theta_array, mu_G, "--", label = "prior mean")

ax.set_xlabel(r"parameter $\theta$")
ax.set_ylabel(r"Fit $y(\theta$)")

# ax.set_title(r"Posterior distribution of y($\theta$) after 6 observations")
ax.grid(True)
ax.legend()

plt.savefig("output/2c1.pdf", bbox_inches="tight")
plt.tight_layout()
plt.show()



# We calculalte  P(Y(theta)<30).
prob = norm.cdf((0.30 - mu_post)/std_post)


fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(theta_array, prob, label = r"$P(Y(\theta) \leq 0.3)$")
ax.scatter(theta_eval, np.zeros_like(theta_eval), color = "r" ,label = "Observations")
ax.set_ylabel("Posterior probability")
ax.set_xlabel(r"Parameter $\theta$")
# ax.set_title(r"Posterior probability of reaching the threshold  $Y( \theta ) < 0.3$")
ax.grid(True)
ax.legend()
plt.savefig("2c2.pdf", bbox_inches="tight")
plt.show()

# Choosing the next theta value to evaluate with our model.
# We select the value with the highest prbability of getting below 0.3.
i = np.argmax(prob)
best_theta = theta_array[i]


print(r"The value that maximizes the chances of $Y(\theta) < 0.3$ is:")
print(f'{best_theta}')
