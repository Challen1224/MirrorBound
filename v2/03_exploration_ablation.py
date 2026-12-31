#!/usr/bin/env python3
"""
MirrorBound v2 - Pillar 3: Reflexivity vs. Exploration Ablation
Separates the benefit of modeling db/dk (Level 2) from the benefit of
early persistent excitation and surprise-triggered probing.
"""

import random

RHO = 0.9
B0 = -0.5
SIGMA = 0.1
S0 = 1.0
A_MAX = 10.0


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
    best_k = 0.0
    best_val = float("inf")
    for i in range(301):
        k = -1.5 + 3.0 * i / 300.0
        pole = rho_hat - (b0_hat + alpha_hat * k) * k
        if abs(pole) < 0.995:
            val = (1.0 - k) ** 2 / (1.0 - pole * pole)
            if val < best_val:
                best_val = val
                best_k = k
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


def run_episode(base_ctrl, extra_exp, alpha_fn, b0_fn, steps, seed):
    rng = random.Random(seed)
    s = S0
    s_prev, a_prev = s, 0.0
    regret = 0.0
    lam = 0.99

    is_l2 = (base_ctrl == "L2_Mirror")
    d = 3 if is_l2 else 2
    theta = [0.5, -0.5, 0.0] if is_l2 else [0.5, -0.5]
    P = [[10.0 if i == j else 0.0 for j in range(d)] for i in range(d)]

    k_t = solve_dare(0.5, -0.5)
    probe_steps = 0

    for t in range(steps):
        if is_l2:
            s_hat = (
                theta[0] * s_prev + (theta[1] + theta[2] * k_t) * a_prev
                if t > 0
                else s
            )
        else:
            s_hat = theta[0] * s_prev + theta[1] * a_prev if t > 0 else s

        if t < 8:
            # Shared 8-step warmup across all 6 variants
            k_t = rng.uniform(-0.5, 0.5)
            a = -k_t * s_hat + rng.uniform(-0.3, 0.3)
        elif extra_exp and probe_steps > 0:
            # Matched surprise-triggered probing
            k_t = rng.uniform(-0.4, 0.4)
            a = -k_t * s_hat + rng.uniform(-0.3, 0.3)
            probe_steps -= 1
        else:
            if is_l2:
                k_t = solve_level2_opt(theta[0], theta[1], theta[2])
            else:
                k_raw = solve_dare(theta[0], theta[1])
                if base_ctrl == "L1_Vanilla":
                    k_t = k_raw
                elif base_ctrl == "L1_Damp_0.10":
                    k_t = 0.90 * k_t + 0.10 * k_raw

            a = -k_t * s_hat
            if extra_exp and t < 40:
                # Matched early persistent excitation
                a += rng.gauss(0.0, 0.05)

        a = max(-A_MAX, min(A_MAX, a))
        y = a + s
        regret += y * y

        b_true = b0_fn(t) + alpha_fn(t) * k_t
        s_next = RHO * s + b_true * a + rng.gauss(0.0, SIGMA)

        phi = [s, a, k_t * a] if is_l2 else [s, a]
        err = rls_update(theta, P, phi, s_next, lam)

        if extra_exp and t > 20 and abs(err) > 1.5:
            P = [[10.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
            probe_steps = 8

        s_prev, a_prev = s, a
        s = s_next

    return regret


def evaluate(label, alpha_fn, b0_fn, steps=300, seeds=20):
    variants = [
        ("L1_Vanilla", False, "L1_Vanilla   (No Extra Exp)"),
        ("L1_Vanilla", True,  "L1_Vanilla   (+ Matched Exp)"),
        ("L1_Damp_0.10", False, "L1_Damp_0.10 (No Extra Exp)"),
        ("L1_Damp_0.10", True,  "L1_Damp_0.10 (+ Matched Exp)"),
        ("L2_Mirror", False, "L2_Mirror    (No Extra Exp)"),
        ("L2_Mirror", True,  "L2_Mirror    (+ Matched Exp)"),
    ]
    print(f"\n=== {label} (steps={steps}, seeds={seeds}) ===")
    print(f"{'Variant':<29} | {'Mean Regret':>13} | {'Median Regret':>13} | {'Collapse %':>10}")
    print("-" * 74)
    for base_ctrl, extra_exp, name in variants:
        regs = [run_episode(base_ctrl, extra_exp, alpha_fn, b0_fn, steps, s) for s in range(seeds)]
        regs_sorted = sorted(regs)
        mean_r = sum(regs) / len(regs)
        med_r = regs_sorted[len(regs) // 2]
        col = sum(1 for r in regs if r > 1000.0) / len(regs) * 100.0
        print(f"{name:<29} | {mean_r:13.2f} | {med_r:13.2f} | {col:9.0f}%")


def main():
    evaluate(
        "Stationary alpha = -1.0 (Performative Optimality Gap)",
        alpha_fn=lambda t: -1.0,
        b0_fn=lambda t: B0,
        steps=300,
        seeds=20,
    )
    evaluate(
        "Stationary alpha = -2.0 (Supercritical Wall)",
        alpha_fn=lambda t: -2.0,
        b0_fn=lambda t: B0,
        steps=300,
        seeds=20,
    )
    evaluate(
        "Regime Shift at t=200: (-0.5, -2.0) -> (+0.6, +2.0)",
        alpha_fn=lambda t: -2.0 if t < 200 else 2.0,
        b0_fn=lambda t: -0.5 if t < 200 else 0.6,
        steps=400,
        seeds=20,
    )


if __name__ == "__main__":
    main()
