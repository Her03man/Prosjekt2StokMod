import numpy as np
import matplotlib.pyplot as plt
import random
import scipy

# Define parameters 
lam = 5     # per hour
mu = 6  # per hour
days = 50 * 60

def exp_quantile(u: float, rate: float) -> float :

    """
    Inverse of the CDF of the expontential distribution
    
    u: sample from U(0, 1)
    rate: inverse of the expected value

    Returns a sample from the expontential distribution
    """

    return -1 / rate * np.log(1 - u)


def sojourn_time(state: int, lam: float, mu: float) -> float:

    """
    Samples a sojourn time from X(t)

    state: numbers of patients in the system
    lam: the constant birth rate
    mu: the constant death rate

    Returns a sojourn time
    """

    u = random.uniform(0, 1)

    if state == 0:
        return exp_quantile(u, lam)

    return exp_quantile(u, lam + mu)

def jump(state: int, lam: float, mu: float) -> int:

    """
    Finds the next state of X(t) if X changes states

    state: numbers of patients in the system
    lam: the constant birth rate
    mu: the constant death rate

    Returns a state
    """

    if state == 0:
        return 1

    
    u = random.uniform(0, 1)

    if u <= lam / (mu + lam): 
            return state + 1
    
    return state - 1 


t = 0
state = 0

# Simulating X(t) for 50 days
area = 0
while t < days:

    dt = sojourn_time(state, lam, mu)

    # Shorten the time interval for the last step
    if t + dt > days:
            area += (days - t) * state
            break

    # L is the average state over time
    # so area measures the integral over the states
    # with regard to time 
    state = jump(state, lam, mu)
    area += dt * state
    t += dt
    

print(f"After {days/60} days there are {state} patients in the UCC")

# Estimate the expected time a patient spends in the UCC
L = area / days
W = 1/ lam * L      # Little's law

print(f"The average time before a patient leaves the system is {round(W, 3)} hours")

# Finding a confidence interval of W
N = 30
W = np.zeros(30)

for i in range(N):

     t = 0
     area = 0  

     while t < days:
        dt = sojourn_time(state, lam, mu)

        # Shorten the time interval for the last step
        if t + dt > days:
                area += (days - t) * state
                break
        t += dt

        # L is the average state over time
        # so area measures the integral over the states
        # with regard to time 
        area += dt * state      
        state = jump(state, lam, mu)
   
        

     # Estimate the expected time a patient spends in the UCC
     L = area/ days
     W[i] = 1/ lam * L      # Little's law


W_bar = np.mean(W)
S = np.std(W, ddof = 1)
t_quantile = scipy.special.stdtrit(29, 0.975)
conf_interval = (W_bar - S/ np.sqrt(30) * t_quantile, W_bar + S/ np.sqrt(30) * t_quantile)
print(f"The confidence interval of W is [{round(conf_interval[0], 3)}, {round(conf_interval[1], 3)}] hours")


# Simulating for 12 hours and plotting 
t = 0
state = 0
hours = 12

# Simulating X(t) for 50 days
X = [0]
t_list = [0]
while t < hours:
    t += sojourn_time(state, lam, mu)
    state = jump(state, lam, mu)
    X.append(state)
    t_list.append(t)

# Plotting
fig, ax = plt.subplots()

for i in range(len(t_list) - 1):
    ax.hlines(y=X[i], xmin=t_list[i], xmax=t_list[i+1], linewidth=2)

#ax.set_title("A simulation of X(t)")
ax.set_xlabel("t (hours)")
ax.set_ylabel("Patients")
ax.set_xlim(0, hours)
plt.savefig("output/1b.pdf")