#!/usr/bin/env python3
"""
MirrorBound v2 - Pillar 2: Stronger Equal-Information Adaptive Baselines
Tests whether damped LQR, trust-region gain clipping, or fast-forgetting RLS
can survive reflexive coupling and regime shifts without modeling db/dk.
"""

import math
import random

RHO = 0.9
B0 = -0.5
SIGMA = 0.1
S0 = 1.0
A_MAX = 10.0
ALPHAS = [-0.6, -0.7, -0.8, -1.0, -2.0]


def solve_dare(rho, b, max_iter=500, tol=1e-12):
    if abs(b) < 1e-12:
        return 1.0
    p = 1.0
    for _ in range(max_iter):
        k = (1.0 + p * rho * b) / (1.0 + p * b * b)
        p_next = (1.0 - k) ** 2 + p * (rho - b * k) ** 2
        if abs(p_next - p) < tol:
            return k
        p = p_next
    return (1.0 + p * rho * b) / (1.0 + p * b * b)


def solve_level2_opt(rho_hat, b0_hat, alpha_hat):
    """Grid + local refinement for min_k (1-k)^2 / (1 - (rho - (b0 + alpha*k)*k)^2)."""
    best_k = 0.0
    best_val = float("inf")
    # Coarse grid over [-1.5, 1.5]
    for i in range(301):
        k = -1.5 + 3.0 * i / 300.0
        pole = rho_hat - (b0_hat + alpha_hat * k) * k
        if abs(pole) < 0.995:
            val = (1.0 - k) ** 2 / (1.0 - pole * pole)
            if val < best_val:
                best_val = val
                best_k = k
    # Fine refinement around best_k
    lo, hi = best_k - 0.02, best_k + 0.02
    for i in range(41):
        k = lo + (hi - lo) * i / 40.0
        pole = rho_hat - (b0_hat + alpha_hat * k) * k
        if abs(pole) < 0.995:
            val = (1.0 - k) ** 2 / (1.0 - pole * pole)
            if val < best_val:
                best_val = val
                best_k = k
    return best_k


def rls_update(theta, P, phi, y_obs, lam):
    d = len(theta)
    Pphi = [sum(P[i][j] * phi[j] for j in range(d)) for i in range(d)]
    denom = lam + sum(phi[i] * Pphi[i] for i in range(d))
    K = [Pphi[i] / denom for i in range(d)]
    pred = sum(theta[i] * phi[i] for i in range(d))
    err = y_obs - pred
    for i in range(d):
        theta[i] += K[i] * err
    for i in range(d):
        for j in range(d):
            P[i][j] = (P[i][j] - K[i] * Pphi[j]) / lam
    return err


def run_episode(controller, alpha_fn, b0_fn, steps, seed):
    rng = random.Random(seed)
    s = S0
    s_prev, a_prev = s, 0.0
    regret = 0.0

    is_l2 = (controller == "L2_Mirror")
    lam = 0.90 if controller == "L1_FastRLS" else 0.99

    if is_l2:
        theta = [0.5, -0.5, 0.0]
        P = [[10.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    else:
        theta = [0.5, -0.5]
        P = [[10.0, 0.0], [0.0, 10.0]]

    k_t = solve_dare(0.5, -0.5)
    probe_steps = 0

    for t in range(steps):
        if is_l2:
            s_hat = (
                theta[0] * s_prev
                + (theta[1] + theta[2] * k_t) * a_prev
                if t > 0
                else s
            )
        else:
            s_hat = theta[0] * s_prev + theta[1] * a_prev if t > 0 else s

        if t < 8:
            # Shared warmup excitation across all controllers
            k_t = rng.uniform(-0.5, 0.5)
            a = -k_t * s_hat + rng.uniform(-0.3, 0.3)
        elif is_l2 and probe_steps > 0:
            # Brief surprise-triggered probing for L2 on regime shift
            k_t = rng.uniform(-0.4, 0.4)
            a = -k_t * s_hat + rng.uniform(-0.3, 0.3)
            probe_steps -= 1
        else:
            if is_l2:
                k_target = solve_level2_opt(theta[0], theta[1], theta[2])
                k_t = k_target
            else:
                k_raw = solve_dare(theta[0], theta[1])
                if controller == "L1_Vanilla" or controller == "L1_FastRLS":
                    k_t = k_raw
                elif controller == "L1_Damp_0.25":
                    k_t = 0.75 * k_t + 0.25 * k_raw
                elif controller == "L1_Damp_0.10":
                    k_t = 0.90 * k_t + 0.10 * k_raw
                elif controller == "L1_TrustReg":
                    delta = max(-0.05, min(0.05, k_raw - k_t))
                    k_t = max(-1.0, min(1.0, k_t + delta))

            a = -k_t * s_hat
            if is_l2 and t < 40:
                # Tiny persistent excitation during early identification
                a += rng.gauss(0.0, 0.05)

        a = max(-A_MAX, min(A_MAX, a))
        y = a + s
        regret += y * y

        b_true = b0_fn(t) + alpha_fn(t) * k_t
        s_next = RHO * s + b_true * a + rng.gauss(0.0, SIGMA)

        if is_l2:
            err = rls_update(theta, P, [s, a, k_t * a], s_next, lam)
            if t > 20 and abs(err) > 1.5:
                # Surprise reset for regime shift
                P = [[10.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
                probe_steps = 8
        else:
            rls_update(theta, P, [s, a], s_next, lam)

        s_prev, a_prev = s, a
        s = s_next

    return regret


def evaluate(controllers, label, alpha_fn, b0_fn, steps=300, seeds=20):
    print(f"\n=== {label} (steps={steps}, seeds={seeds}) ===")
    print(f"{'Controller':<15} | {'Mean Regret':>13} | {'Median Regret':>13} | {'Collapse %':>10}")
    print("-" * 60)
    for ctrl in controllers:
        regs = [run_episode(ctrl, alpha_fn, b0_fn, steps, s) for s in range(seeds)]
        regs_sorted = sorted(regs)
        mean_r = sum(regs) / len(regs)
        med_r = regs_sorted[len(regs) // 2]
        col = sum(1 for r in regs if r > 1000.0) / len(regs) * 100.0
        print(f"{ctrl:<15} | {mean_r:13.2f} | {med_r:13.2f} | {col:9.0f}%")


def main():
    controllers = [
        "L1_Vanilla",
        "L1_FastRLS",
        "L1_Damp_0.25",
        "L1_Damp_0.10",
        "L1_TrustReg",
        "L2_Mirror",
    ]

    for alpha in ALPHAS:
        evaluate(
            controllers,
            f"Stationary alpha = {alpha:.1f}",
            alpha_fn=lambda t, a=alpha: a,
            b0_fn=lambda t: B0,
            steps=300,
            seeds=20,
        )

    evaluate(
        controllers,
        "Regime Shift at t=200: (-0.5, -2.0) -> (+0.6, +2.0)",
        alpha_fn=lambda t: -2.0 if t < 200 else 2.0,
        b0_fn=lambda t: -0.5 if t < 200 else 0.6,
        steps=400,
        seeds=20,
    )


if __name__ == "__main__":
    main()
