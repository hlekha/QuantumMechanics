#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn
import matplotlib.pyplot as plt


def potential(x, f):
    return (x.square() - f**2).square()


def train_state(f, *, odd=False, L=5.0, steps=2000):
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
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(steps):
        optimizer.zero_grad()
        energy, _ = evaluate(grid)
        energy.backward()
        optimizer.step()

    plot_grid = torch.linspace(-L, L, 2001, dtype=torch.float64).reshape(-1, 1)
    energy, psi = evaluate(plot_grid)
    return plot_grid[:, 0].numpy(), psi.detach().numpy(), energy.item()

torch.manual_seed(0)
x, psi0, E0 = train_state(f=1)

f = 1
_, psi1, E1 = train_state(f=f, odd=True)
V = (x**2 - f**2)**2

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

plt.tight_layout()
plt.show()
print(f"E0 = {E0:.6f}  |  reference ≈ 1.137786")

