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



