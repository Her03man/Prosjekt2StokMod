import numpy as np
from matplotlib import pyplot as plt
import scipy.stats as stats

#Oppgave 1f
lambd = 5
mu = 6
p = np.linspace(0, 1, 200)

W_U = 1 / (mu - p*lambd)
W_N = mu / ((mu - lambd)*(mu - p*lambd))

plt.plot(p, W_U, label="Urgent patients")
plt.plot(p, W_N, label="Normal patients")

plt.xlabel("Proportion of urgent patients (p)")
plt.ylabel("Expected time in UCC (hours)")
plt.legend()
plt.grid()
plt.show()


#oppgave 1g
def Urgent_normal_sim(days):
    state_N = 0
    state_U = 0
    t = 0
    hours = 24*days

    #lagring av historikk
    t_list = [0]
    N_list = [0]
    U_list = [0]

    while t < hours:
        time_to_new_pas = np.random.exponential(scale=1/lambd)
        time_to_treat = np.random.exponential(scale=1/mu)

        if (state_N != 0 or state_U != 0) and (time_to_treat < time_to_new_pas):
            if state_U == 0:
                state_N -= 1
            else:
                state_U -= 1

            t += time_to_treat

        else:
            u = np.random.uniform()

            if u < 0.8:
                state_U += 1
            else:
                state_N += 1

            t += time_to_new_pas
        
        if t > hours:
            t_list.append(hours)
            N_list.append(N_list[-1])
            U_list.append(U_list[-1])
            break

        t_list.append(t)
        N_list.append(state_N)
        U_list.append(state_U)
    
    return t_list, N_list, U_list

t_list, N_list, U_list = Urgent_normal_sim(50)

#counting the average number of N and U patients
W_U_estimates = np.zeros(30)
W_N_estimates = np.zeros(30)

for k in range(30):
    t_list, N_list, U_list = Urgent_normal_sim(50)  

    area_N = 0
    area_U = 0

    for i in range(1, len(t_list)):
        dt = t_list[i] - t_list[i-1]

        area_N += dt * N_list[i-1]
        area_U += dt * U_list[i-1]

    tot_time = t_list[-1] - t_list[0]

    W_U_estimates[k] = (area_U / tot_time) / (0.8 * lambd)
    W_N_estimates[k] = (area_N / tot_time) / (0.2 * lambd)


#CI interval
CI_U = stats.t.interval(
    confidence=0.95,
    df=len(W_U_estimates) - 1,
    loc=np.mean(W_U_estimates),
    scale=stats.sem(W_U_estimates)
)

CI_N = stats.t.interval(
    confidence=0.95,
    df=len(W_N_estimates) - 1,
    loc=np.mean(W_N_estimates),
    scale=stats.sem(W_N_estimates)
)

print(f"W_U mean: {np.mean(W_U_estimates):.3f}, CI_U: ({CI_U[0]:.3f}, {CI_U[1]:.3f})")
print(f"W_N mean: {np.mean(W_N_estimates):.3f}, CI_N: ({CI_N[0]:.3f}, {CI_N[1]:.3f})")

#plotting
times = np.array(t_list)
normal = np.array(N_list)
urgent = np.array(U_list)
total = normal + urgent

# Only intervals that start before 12 hours
mask = times[:-1] < 12
starts = times[:-1][mask]
ends = np.minimum(times[1:][mask], 12)

fig, ax = plt.subplots()

ax.hlines(total[:-1][mask], starts, ends,
          color="tab:blue", linewidth=2, label="Total patients")
ax.hlines(urgent[:-1][mask], starts, ends,
          color="tab:orange", label="Urgent patients")

ax.set_xlim(0, 12)
ax.set_xlabel("Time (hours)")
ax.set_ylabel("Number of patients")
ax.legend()
plt.show()
