#!/usr/bin/env python
# coding: utf-8

# In[10]:


import torch
from torch import nn
import matplotlib.pyplot as plt
import numpy as np

# With λ = 1, the wells are centered at ±f and the barrier is V(0) = f⁴.
def potential(x, f):
    return (x.square() - f**2).square()


def train_state(f, *, odd=False, L=5.0, steps=2000, history=None):
    """Learn a normalized state on [-L, L] and return its grid, values, and energy."""
    # One scalar position feature in, one scalar amplitude out.
    # Tanh gives a smooth function, and double() matches the float64 position grids.

    model = nn.Sequential(
        nn.Linear(1, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 1),
    ).double()

    def evaluate(grid):
         # Track x so autograd can compute the spatial derivative dψ/dx.
        x = grid.detach().requires_grad_(True)
        z = x / L
        s = z.square()

        # Both x and -x give the same s. Softplus makes the learned amplitude
        # smoothly positive, so the network cannot introduce extra nodes.
        amplitude = nn.functional.softplus(model(s))

        # At x = ±L, s = 1 and ψ = 0. This is the finite-domain approximation
        # to a bound state that decays at large |x|.
        psi = (1 - s) * amplitude
        if odd:
            # Multiplying by z gives opposite signs on the two sides and
            # introduces the first excited state's node at x = 0.
            psi = z * psi

        # Each output row depends on its own x value, so differentiating the
        # sum returns one spatial derivative per point. Keep the derivative
        # in the graph so energy.backward() can update the network weights.
        dpsi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]

        # Remove the singleton column to integrate over one position axis.
        position = x[:, 0]
        density = psi[:, 0].square()
        norm_sq = torch.trapezoid(density, position)

        # Rayleigh quotient: integrated kinetic plus potential energy,
        # divided by the squared norm. With ħ = 1 and m = 0.5, the kinetic
        # coefficient is 1. Integration by parts gives the (dψ/dx)² term.
        # Minimizing within the even or odd class targets that class's lowest energy.
        energy = torch.trapezoid(
            dpsi[:, 0].square() + potential(position, f) * density,
            position,
        ) / norm_sq

         # The returned ψ has unit integrated probability on this grid.
        return energy, psi[:, 0] / norm_sq.sqrt()

    grid = torch.linspace(-L, L, 501, dtype=torch.float64).reshape(-1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    for step in range(steps):
        optimizer.zero_grad()
        energy, psi = evaluate(grid)
        if history is not None:
            # Log the scalar energy and a few normalized wavefunction snapshots
            # before each update. Step 0 is the untrained network.
            history["loss"].append(energy.item())
            if step in (0, 25, 100, 250, 1000, 3000):
                history["psi"].append((step, psi.detach().numpy().copy()))

        # Differentiate the energy with respect to the weights, then update them.
        energy.backward()
        optimizer.step()

     # Reevaluate the trained state on a finer grid for plotting and reporting.
    plot_grid = torch.linspace(-L, L, 2001, dtype=torch.float64).reshape(-1, 1)
    energy, psi = evaluate(plot_grid)
    return plot_grid[:, 0].numpy(), psi.detach().numpy(), energy.item()

# Train separate even and odd networks for the paper-matched case f² = 2.
# The seed makes the initial network weights reproducible in the same setup.
torch.manual_seed(0)
h0 = {"loss": [], "psi": []}
h1 = {"loss": [], "psi": []}
x, psi0, E0 = train_state(f=2**0.5, steps=5000, history=h0)

f = 2**0.5
_, psi1, E1 = train_state(f=f, odd=True, steps=5000, history=h1)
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




