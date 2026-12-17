#!/usr/bin/env python
# coding: utf-8

# In[10]:


import torch
from torch import nn
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal


def potential(x, f):
    return (x.square() - f**2).square()


def train_state(f, *, odd=False, L=5.0, steps=2000, history=None):
    model = nn.Sequential(
        nn.Linear(1, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 1),
    ).double()

    def evaluate(grid):
        x = grid.detach().requires_grad_(True)
        z = x / L
        s = z.square()

        amplitude = nn.functional.softplus(model(s))
        psi = (1 - s) * amplitude
        if odd:
            psi = z * psi

        dpsi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]

        position = x[:, 0]
        density = psi[:, 0].square()
        norm_sq = torch.trapezoid(density, position)
        energy = torch.trapezoid(
            dpsi[:, 0].square() + potential(position, f) * density,
            position,
        ) / norm_sq

        return energy, psi[:, 0] / norm_sq.sqrt()

    grid = torch.linspace(-L, L, 501, dtype=torch.float64).reshape(-1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    for step in range(steps):
        optimizer.zero_grad()
        energy, psi = evaluate(grid)
        if history is not None:
            history["loss"].append(energy.item())
            if step in (0, 25, 100, 250, 1000, 3000):
                history["psi"].append((step, psi.detach().numpy().copy()))
        energy.backward()
        optimizer.step()

    plot_grid = torch.linspace(-L, L, 2001, dtype=torch.float64).reshape(-1, 1)
    energy, psi = evaluate(plot_grid)
    return plot_grid[:, 0].numpy(), psi.detach().numpy(), energy.item()

torch.manual_seed(0)
h0 = {"loss": [], "psi": []}
h1 = {"loss": [], "psi": []}
x, psi0, E0 = train_state(f=2**0.5, steps=5000, history=h0)

f = 2**0.5
_, psi1, E1 = train_state(f=f, odd=True, steps=5000, history=h1)
V = (x**2 - f**2)**2


f2 = 2.0

drift = 2 * np.gradient(np.log(np.abs(psi0) + 1e-12), x)
rng = np.random.default_rng(1)
dt, q = 0.005, 1.0
path = np.empty(7500)              
for i in range(path.size):
    for _ in range(20):
        q += np.interp(q, x, drift) * dt + np.sqrt(2 * dt) * rng.standard_normal()
        q = np.clip(q, -4, 4)
    path[i] = q

g = np.linspace(-5, 5, 2001)[1:-1]
h = g[1] - g[0]
_, v = eigh_tridiagonal(2/h**2 + (g**2 - f2)**2, -np.ones(g.size - 1)/h**2,
                        select="i", select_range=(0, 0))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(np.arange(750) * 0.1, path[-750:], lw=1)
ax1.set(title="Equilibrium path", xlabel=r"$\tau$", ylabel="x")

ax2.hist(path, bins=60, density=True, alpha=0.6, label="NN-sampled paths")
ax2.plot(g, v[:, 0]**2 / h, "r-", lw=1.8, label="exact (finite-difference Schrödinger)")
ax2.set(title="Ground state distribution", xlabel="x",
        ylabel=r"$|\psi_0(x)|^2$", xlim=(-3, 3))
ax2.legend()

plt.tight_layout()
plt.show()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.plot(x, psi0, label=f"ψ0 (E0={E0:.4f})")
ax1.plot(x, psi1, label=f"ψ1 (E1={E1:.4f})")
ax1.set_title("Wavefunctions")

ax2.plot(x, V, "k", label="V(x)")
for psi, E, name in [(psi0, E0, "|ψ0|²"), (psi1, E1, "|ψ1|²")]:
    line, = ax2.plot(x, E + psi**2, label=name)
    ax2.axhline(E, color=line.get_color(), ls="--", lw=0.8)
ax2.set_ylim(0, 6)
ax2.set_title(f"Double well, splitting = {E1 - E0:.4f}")

for ax in (ax1, ax2):
    ax.set_xlim(-3, 3)
    ax.set_xlabel("x")
    ax.legend()
plt.figure()
plt.plot(x, psi0**2, label="|ψ0|²")
plt.plot(x, psi1**2, label="|ψ1|²")
plt.xlim(-3, 3); plt.xlabel("x"); plt.ylabel("probability density")
plt.legend(); plt.show()
xt = np.linspace(-5, 5, 501)
fig, axes = plt.subplots(2, 2, figsize=(11, 7))

for row, (hist, final, exact, name) in enumerate(
        [(h0, psi0, 2.289647, "ψ0"), (h1, psi1, 2.752074, "ψ1")]):
    ax_l, ax_p = axes[row]

    ax_l.semilogy(np.abs(np.array(hist["loss"]) - exact))
    ax_l.set(title=f"{name}: loss error", xlabel="step")

    for step, psi in hist["psi"]:
        ax_p.plot(xt, psi, label=f"step {step}")
    ax_p.plot(x, final, "k--", label="final")
    ax_p.set(title=f"{name} during training", xlabel="x", ylabel="ψ(x)", xlim=(-3, 3))
    ax_p.legend(fontsize=8)

plt.tight_layout()
plt.show()
print(f"E0 = {E0:.6f}  |  reference ≈ 2.2896")
print(f"<x^{2}> =", np.trapezoid(x**2 * psi0**2, x))
print(f"<x^{4}> =", np.trapezoid(x**4 * psi0**2, x))


# In[ ]:




