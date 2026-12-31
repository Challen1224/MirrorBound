#!/usr/bin/env python3
"""
Generate MirrorBound v2 publication figures:
1. v2/fig_v2_damping_phase.pdf - Theoretical gamma_crit(alpha) + Empirical Collapse Rates
2. v2/fig_v2_ablation.pdf      - 3x2 Matched-Exploration Ablation (Log Mean Regret)
"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


def make_damping_phase_fig():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    alphas_th = np.array([0.0, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -1.0, -1.5, -2.0])
    dT_abs = np.array([0.000, 0.102, 0.196, 0.324, 0.486, 0.680, 0.902, 1.149, 1.701, 3.286, 5.020])
    gamma_crit = np.minimum(1.0, 2.0 / (1.0 + dT_abs))

    ax1.plot(-alphas_th, gamma_crit, color="#1f4e79", lw=2.2, label=r"$\gamma_{\mathrm{crit}}(\alpha) = \frac{2}{1 + |T'(k_{\mathrm{eq}})|}$")
    ax1.fill_between(-alphas_th, gamma_crit, 1.05, color="#d9534f", alpha=0.15, label="Supercritical Unstable")
    ax1.fill_between(-alphas_th, 0.0, gamma_crit, color="#5cb85c", alpha=0.12, label="Locally Stable ($k_{\\mathrm{eq}} \\neq k^*$)")
    ax1.axhline(0.25, color="#e67e22", ls="--", lw=1.2, label=r"Damped $\gamma = 0.25$")
    ax1.axhline(0.10, color="#8e44ad", ls=":", lw=1.4, label=r"Damped $\gamma = 0.10$")
    ax1.set_xlabel(r"Reflexive Coupling Strength $|\alpha|$")
    ax1.set_ylabel(r"Damping Factor $\gamma$")
    ax1.set_title("(a) Theoretical Damped-LQR Stability Boundary")
    ax1.set_xlim(0.0, 2.0)
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", frameon=True)

    alphas_emp = np.array([0.6, 0.7, 0.8, 1.0, 2.0])
    series = {
        "L1 Vanilla":    ([5, 15, 40, 80, 100], "#d9534f", "-o"),
        "L1 FastRLS":    ([100, 100, 100, 100, 100], "#7f0000", "--s"),
        "L1 Damp 0.25":  ([0, 0, 10, 20, 95], "#e67e22", "-^"),
        "L1 TrustReg":   ([0, 0, 0, 25, 90], "#f1c40f", "-d"),
        "L1 Damp 0.10":  ([0, 0, 0, 0, 35], "#8e44ad", "-v"),
        "L2 Mirror":     ([0, 0, 0, 0, 0], "#2ecc71", "-*"),
    }
    for label, (vals, color, fmt) in series.items():
        ax2.plot(alphas_emp, vals, fmt, color=color, lw=1.8, markersize=6, label=label)

    ax2.axvline(0.74, color="gray", ls="--", lw=1.0, alpha=0.8)
    ax2.text(0.77, 52, r"$|T'(k_{\mathrm{eq}})| = 1$", fontsize=8.5, color="gray")
    ax2.set_xlabel(r"Reflexive Coupling Strength $|\alpha|$")
    ax2.set_ylabel("Collapse Rate (%)")
    ax2.set_title("(b) Empirical Online Collapse (Equal Information)")
    ax2.set_xlim(0.55, 2.05)
    ax2.set_ylim(-5, 108)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="center right", frameon=True)

    plt.tight_layout()
    plt.savefig("v2/fig_v2_damping_phase.pdf", bbox_inches="tight")
    plt.close()
    print("Saved v2/fig_v2_damping_phase.pdf")


def make_ablation_fig():
    fig, ax = plt.subplots(figsize=(9.5, 4.2))

    scenarios = [r"Stationary $\alpha = -1.0$", r"Stationary $\alpha = -2.0$", "Regime Shift ($t=200$)"]
    x = np.arange(len(scenarios))
    width = 0.13

    data = [
        ("L1 Vanilla (No Exp)",     [1548136.23, 8563464.18, 5377622.33], "#c0392b", ""),
        ("L1 Vanilla (+ Exp)",      [154204.24,  969071.26,  922352.17],  "#e74c3c", "//"),
        ("L1 Damp 0.10 (No Exp)",   [84.63,      5477315.03, 4240500.98], "#6c3483", ""),
        ("L1 Damp 0.10 (+ Exp)",    [70.10,      11763.88,   11643.02],   "#a569bd", "//"),
        ("L2 Mirror (No Exp)",      [29.77,      67.07,      76.06],      "#1e8449", ""),
        ("L2 Mirror (+ Exp)",       [29.62,      65.85,      75.77],      "#52be80", "//"),
    ]

    offsets = np.linspace(-2.5 * width, 2.5 * width, len(data))
    for (label, vals, color, hatch), off in zip(data, offsets):
        ax.bar(
            x + off, vals, width, label=label, color=color,
            edgecolor="black", linewidth=0.6, hatch=hatch
        )

    ax.set_yscale("log")
    ax.set_ylabel("Mean Cumulative Regret (Log Scale)")
    ax.set_title("3x2 Matched-Exploration Ablation: Reflexivity vs. Exploration")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylim(10, 3e7)
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(ncol=3, loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig("v2/fig_v2_ablation.pdf", bbox_inches="tight")
    plt.close()
    print("Saved v2/fig_v2_ablation.pdf")


if __name__ == "__main__":
    make_damping_phase_fig()
    make_ablation_fig()
