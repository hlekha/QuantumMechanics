#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt

m0 = 0.5
a = 0.1
N = 750
lam = 1.0
f2 = 2.0

delta = 2.0 * np.sqrt(a)
n_hits = 5
n_therm = 200
n_meas = 10

np.random.seed(12345)

def V(x):
    return lam * (x**2 - f2)**2

def dV(x):
    return 4 * lam * x * (x**2 - f2)

def local_action(xj, left, right):
    return 0.5 * m0 / a * ((right - xj)**2 + (xj - left)**2) + a * V(xj)

def sweep(x):
    for j in range(N):
        left = x[j - 1]
        right = x[(j + 1) % N]
        xj = x[j]
        S_old = local_action(xj, left, right)

        for _ in range(n_hits):
            x_new = xj + np.random.uniform(-delta, delta)
            S_new = local_action(x_new, left, right)
            dS = S_new - S_old
            if dS < 0 or np.random.rand() < np.exp(-dS):
                xj = x_new
                S_old = S_new

        x[j] = xj


x = np.random.normal(0, 1, N)

for _ in range(n_therm):
    sweep(x)

x2_list, x4_list, v2_list, E0_list = [], [], [], []
samples = []

for _ in range(n_meas):
    sweep(x)
    x_next = np.roll(x, -1)
    x_prev = np.roll(x, 1)

    x2_list.append(np.mean(x**2))
    x4_list.append(np.mean(x**4))
    v2_list.append(-np.mean((x_next - x) * (x - x_prev)) / a**2)
    E0_list.append(np.mean(0.5 * x * dV(x) + V(x)))
    samples.append(x.copy())

for label, vals in [("<x^2>", x2_list), ("<x^4>", x4_list), ("<v^2>", v2_list), ("E0", E0_list)]:
    mean = np.mean(vals)
    err = np.std(vals, ddof=1) / np.sqrt(len(vals))
    print(f"{label} = {mean:.4f} +- {err:.4f}")

x_grid = np.linspace(-3, 3, 400)
dx = x_grid[1] - x_grid[0]
diag = 1.0 / (m0 * dx**2) + V(x_grid)
off = -0.5 / (m0 * dx**2) * np.ones(len(x_grid) - 1)
H = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
evals, evecs = np.linalg.eigh(H)
psi0_sq = evecs[:, 0]**2 / dx

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

tau = np.arange(N) * a
ax1.plot(tau, samples[-1], lw=1)
ax1.set_xlabel(r"$\tau$")
ax1.set_ylabel("x")
ax1.set_title("Equilibrium path")

ax2.hist(np.concatenate(samples), bins=60, density=True, alpha=0.6, label=f"Monte Carlo (a = {a}, {n_meas} sweeps)")

ax2.plot(x_grid, psi0_sq, "r-", lw=1.8, label="exact (finite-difference Schrödinger)")
ax2.set_xlim(-3, 3)
ax2.set_xlabel("x")
ax2.set_ylabel(r"$|\psi_0(x)|^2$")
ax2.set_title("Ground state distribution")
ax2.legend()

plt.tight_layout()
plt.savefig("path_integral_results.png", dpi=150)
plt.show()


# In[ ]:




