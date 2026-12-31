import random

def solve_dare_1d(rho, b):
    P = 1.0
    for _ in range(150):
        denom = 1.0 + P * (b ** 2)
        k = (1.0 + P * b * rho) / denom
        P_new = (1.0 - k) ** 2 + P * ((rho - b * k) ** 2)
        if abs(P_new - P) < 1e-11 or P_new > 1e6:
            P = min(P_new, 1e6)
            break
        P = P_new
    return P, k

def solve_reflexive_opt(rho_hat, b0_hat, alpha_hat):
    best_k = 0.0
    best_cost = float('inf')
    for i in range(-300, 301):
        k = i / 200.0
        b_eff = b0_hat + alpha_hat * k
        pole = rho_hat - b_eff * k
        if abs(pole) < 0.98:
            cost = ((1.0 - k) ** 2) / (1.0 - pole ** 2)
            if cost < best_cost:
                best_cost = cost
                best_k = k
    return best_k

def T_op(k, rho, b0, alpha):
    _, k_next = solve_dare_1d(rho, b0 + alpha * k)
    return k_next

def find_fixed_point_slope(rho, b0, alpha):
    for i in range(-1000, 1000):
        k1, k2 = i / 1000.0, (i + 1) / 1000.0
        f1 = T_op(k1, rho, b0, alpha) - k1
        f2 = T_op(k2, rho, b0, alpha) - k2
        if f1 * f2 <= 0:
            lo, hi = k1, k2
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if (T_op(lo, rho, b0, alpha) - lo) * (T_op(mid, rho, b0, alpha) - mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            k_eq = 0.5 * (lo + hi)
            eps = 1e-5
            slope = abs((T_op(k_eq + eps, rho, b0, alpha) - T_op(k_eq - eps, rho, b0, alpha)) / (2 * eps))
            return k_eq, slope
    return None, None

def rls_update(theta, P, x, y, lam=0.95):
    n = len(theta)
    Px = [sum(P[i][j] * x[j] for j in range(n)) for i in range(n)]
    denom = lam + sum(x[i] * Px[i] for i in range(n))
    K = [Px[i] / denom for i in range(n)]
    pred = sum(theta[i] * x[i] for i in range(n))
    err = y - pred
    theta_new = [theta[i] + K[i] * err for i in range(n)]
    P_new = [[(P[i][j] - K[i] * Px[j]) / lam for j in range(n)] for i in range(n)]
    return theta_new, P_new

def run_sweep_point(alpha, seeds=20, steps=300, rho=0.9, b0=-0.5, noise_std=0.1, action_limit=10.0):
    regret_l1_total = 0.0
    regret_l2_total = 0.0

    for seed in range(seeds):
        rng = random.Random(seed)
        noises = [rng.gauss(0.0, noise_std) for _ in range(steps)]
        probe_rng = random.Random(seed + 999)

        # Level 1: Adaptive LQR
        s = 1.0
        theta = [0.5, -0.5]
        P = [[10.0, 0.0], [0.0, 10.0]]
        prev_s, prev_a, k = None, None, 0.0
        r1 = 0.0
        for t in range(steps):
            if prev_s is None:
                k, a = 0.0, 0.0
            else:
                s_pred = theta[0] * prev_s + theta[1] * prev_a
                _, k = solve_dare_1d(theta[0], theta[1])
                a = max(-action_limit, min(action_limit, -k * s_pred))
            y = a + s
            r1 += y * y
            s_obs = y - a
            if prev_s is not None:
                theta, P = rls_update(theta, P, [prev_s, prev_a], s_obs, lam=0.95)
            prev_s, prev_a = s_obs, a
            s = rho * s + (b0 + alpha * k) * a + noises[t]
        regret_l1_total += r1

        # Level 2: MirrorBound Reflexive Self-Model
        s = 1.0
        theta = [0.5, -0.5, 0.0]
        P = [[10.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        prev_s, prev_a, prev_k = None, None, None
        r2 = 0.0
        for t in range(steps):
            if prev_s is None:
                k, a = 0.0, 0.0
            else:
                s_pred = theta[0] * prev_s + (theta[1] + theta[2] * prev_k) * prev_a
                if t < 15:
                    k = probe_rng.uniform(-0.3, 0.3)
                else:
                    k = solve_reflexive_opt(theta[0], theta[1], theta[2])
                a = max(-action_limit, min(action_limit, -k * s_pred))
            y = a + s
            r2 += y * y
            s_obs = y - a
            if prev_s is not None:
                theta, P = rls_update(theta, P, [prev_s, prev_a, prev_k * prev_a], s_obs, lam=0.98)
            prev_s, prev_a, prev_k = s_obs, a, k
            s = rho * s + (b0 + alpha * k) * a + noises[t]
        regret_l2_total += r2

    return regret_l1_total / seeds, regret_l2_total / seeds

def main():
    print("=== MirrorBound-05: Reflexive Phase-Transition Sweep (20 seeds, 300 steps) ===")
    print(f"{'alpha':>6} | {'k_eq':>8} | {'|T\'(k_eq)|':>10} | {'L1 (LQR) Regret':>15} | {'L2 (Mirror) Regret':>18} | {'Ratio':>10}")
    print("-" * 82)
    for alpha in [0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.5, -2.0]:
        k_eq, slope = find_fixed_point_slope(0.9, -0.5, alpha)
        r1, r2 = run_sweep_point(alpha)
        print(f"{alpha:6.1f} | {k_eq:8.4f} | {slope:10.3f} | {r1:15,.2f} | {r2:18,.2f} | {r1/r2:9,.1f}x")

if __name__ == "__main__":
    main()