#!/usr/bin/env python3
"""
MirrorBound v2 - Pillar 1: Exact Instability & Basin Boundaries
Separates local linear stability (|T'(k_eq)| < 1) from global basin collapse
and online RLS escape across alpha in [0.0, -2.0].
"""

import math
import random

RHO = 0.9
B0 = -0.5
SIGMA = 0.1
S0 = 1.0
A_MAX = 10.0
ALPHAS = [0.0, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -1.0, -1.5, -2.0]


def solve_dare(rho, b, max_iter=500, tol=1e-12):
    """Exact 1D DARE gain k for cost (s + a)^2 and s' = rho*s + b*a."""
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


def T_op(k, alpha, rho=RHO, b0=B0):
    return solve_dare(rho, b0 + alpha * k)


def find_keq(alpha, lo=-1.0, hi=0.5, tol=1e-10):
    """Bisection for fixed point T(k) = k."""
    f = lambda k: T_op(k, alpha) - k
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        # Fallback coarse scan
        best_k, best_err = 0.0, float("inf")
        for i in range(1000):
            k = -1.5 + 3.0 * i / 999.0
            err = abs(f(k))
            if err < best_err:
                best_err, best_k = err, k
        return best_k
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fmid = f(mid)
        if abs(fmid) < tol or (hi - lo) < tol:
            return mid
        if flo * fmid <= 0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


def derivative_T(k, alpha, eps=1e-6):
    return (T_op(k + eps, alpha) - T_op(k - eps, alpha)) / (2.0 * eps)


def analyze_deterministic_basin(alpha, k_eq):
    """
    Sweep k0 in [-2.0, 2.0] under k_{t+1} = T(k_t).
    Returns (k_min, k_max, frac_converged, has_period2_cycle).
    """
    grid = [-2.0 + 4.0 * i / 400.0 for i in range(401)]
    converged = []
    has_cycle = False

    for k0 in grid:
        k = k0
        for _ in range(200):
            k = T_op(k, alpha)
        k_next = T_op(k, alpha)
        if abs(k - k_eq) < 1e-3 and abs(k_next - k_eq) < 1e-3:
            converged.append(k0)
        elif abs(T_op(k_next, alpha) - k) < 1e-2 and abs(k_next - k) > 0.05:
            has_cycle = True

    if not converged:
        return None, None, 0.0, has_cycle
    return min(converged), max(converged), len(converged) / len(grid), has_cycle


def run_level1_rls(alpha, seeds=20, steps=300, k_min=None, k_max=None):
    """Run online Level-1 Adaptive LQR (2D RLS + DARE) and track basin escapes."""
    regrets = []
    collapsed = 0
    escaped_basin = 0

    for seed in range(seeds):
        rng = random.Random(seed)
        s = S0
        # 2D RLS state for theta = [rho_hat, b_hat]
        theta = [0.5, -0.5]
        P = [[10.0, 0.0], [0.0, 10.0]]
        lam = 0.99
        regret = 0.0
        did_escape = False

        s_prev = s
        a_prev = 0.0
        k_t = solve_dare(theta[0], theta[1])

        for t in range(steps):
            # Predict s_t and act
            s_hat = theta[0] * s_prev + theta[1] * a_prev if t > 0 else s
            if t < 5:
                # Minimal warmup excitation
                a = rng.uniform(-0.5, 0.5)
            else:
                k_t = solve_dare(theta[0], theta[1])
                if k_min is not None and (k_t < k_min or k_t > k_max):
                    did_escape = True
                a = -k_t * s_hat
                a = max(-A_MAX, min(A_MAX, a))

            y = a + s
            regret += y * y

            # True reflexive dynamics
            b_true = B0 + alpha * k_t
            s_next = RHO * s + b_true * a + rng.gauss(0.0, SIGMA)

            # 2D RLS update on observed s_next = rho*s + b*a
            phi = [s, a]
            Pphi = [P[0][0] * phi[0] + P[0][1] * phi[1],
                    P[1][0] * phi[0] + P[1][1] * phi[1]]
            denom = lam + phi[0] * Pphi[0] + phi[1] * Pphi[1]
            K_rls = [Pphi[0] / denom, Pphi[1] / denom]
            err = s_next - (theta[0] * phi[0] + theta[1] * phi[1])
            theta[0] += K_rls[0] * err
            theta[1] += K_rls[1] * err

            # Covariance update
            for i in range(2):
                for j in range(2):
                    P[i][j] = (P[i][j] - K_rls[i] * Pphi[j]) / lam

            s_prev, a_prev = s, a
            s = s_next

        regrets.append(regret)
        if regret > 1000.0:
            collapsed += 1
        if did_escape:
            escaped_basin += 1

    mean_regret = sum(regrets) / len(regrets)
    return mean_regret, collapsed / seeds, escaped_basin / seeds


def main():
    header = (
        f"{'alpha':>6} | {'k_eq':>7} | {'|T\'|':>6} | {'k_sing':>7} | "
        f"{'Det Basin [k_min, k_max]':>24} | {'P2?':>3} | "
        f"{'RLS Esc':>7} | {'Collapse':>8} | {'Mean Regret':>12}"
    )
    print(header)
    print("-" * len(header))

    for alpha in ALPHAS:
        k_eq = find_keq(alpha)
        dT = abs(derivative_T(k_eq, alpha))
        k_sing = f"{(-B0 / alpha):7.3f}" if abs(alpha) > 1e-9 else "    inf"
        k_min, k_max, frac, has_cycle = analyze_deterministic_basin(alpha, k_eq)

        if k_min is None:
            basin_str = f"{'EMPTY (unstable)':>24}"
        else:
            basin_str = f"[{k_min:6.3f}, {k_max:6.3f}] ({int(frac*100):3d}%)"

        mean_reg, col_rate, esc_rate = run_level1_rls(
            alpha, seeds=20, steps=300, k_min=k_min, k_max=k_max
        )
        p2_str = "YES" if has_cycle else " NO"
        print(
            f"{alpha:6.2f} | {k_eq:7.4f} | {dT:6.3f} | {k_sing} | "
            f"{basin_str:>24} | {p2_str:>3} | "
            f"{esc_rate*100:6.0f}% | {col_rate*100:7.0f}% | {mean_reg:12.2f}"
        )


if __name__ == "__main__":
    main()
