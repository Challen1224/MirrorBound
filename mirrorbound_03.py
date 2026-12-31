import random

def solve_dare_1d(rho, b):
    P = 1.0
    for _ in range(100):
        denom = 1.0 + P * (b ** 2)
        k = (1.0 + P * b * rho) / denom
        P_new = (1.0 - k) ** 2 + P * ((rho - b * k) ** 2)
        if abs(P_new - P) < 1e-9 or P_new > 1e6:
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

def rls_update(theta, P, x, y, lam=0.98):
    n = len(theta)
    Px = [sum(P[i][j] * x[j] for j in range(n)) for i in range(n)]
    denom = lam + sum(x[i] * Px[i] for i in range(n))
    K = [Px[i] / denom for i in range(n)]
    pred = sum(theta[i] * x[i] for i in range(n))
    err = y - pred
    theta_new = [theta[i] + K[i] * err for i in range(n)]
    P_new = [[(P[i][j] - K[i] * Px[j]) / lam for j in range(n)] for i in range(n)]
    return theta_new, P_new

def run_trial(seed, steps=300, rho=0.9, b_0=-0.5, alpha=-2.0, noise_std=0.1, action_limit=10.0):
    rng = random.Random(seed)
    noises = [rng.gauss(0.0, noise_std) for _ in range(steps)]
    probe_rng = random.Random(seed + 999)

    # --- Agent B: Adaptive LQR (Level 1: unaware b depends on own gain k) ---
    s_b = 1.0
    theta_b = [0.5, -0.5]
    P_b = [[10.0, 0.0], [0.0, 10.0]]
    regret_b = 0.0
    max_s_b = abs(s_b)
    prev_s, prev_a = None, None
    k_b = 0.0

    for t in range(steps):
        if prev_s is None:
            k_b = 0.0
            a = 0.0
        else:
            s_pred = theta_b[0] * prev_s + theta_b[1] * prev_a
            _, k_b = solve_dare_1d(theta_b[0], theta_b[1])
            a = max(-action_limit, min(action_limit, -k_b * s_pred))

        y = a + s_b
        regret_b += y * y
        s_obs = y - a

        if prev_s is not None:
            theta_b, P_b = rls_update(theta_b, P_b, [prev_s, prev_a], s_obs, lam=0.95)

        prev_s, prev_a = s_obs, a
        b_true = b_0 + alpha * k_b
        s_b = rho * s_b + b_true * a + noises[t]
        max_s_b = max(max_s_b, abs(s_b))

    # --- Agent C: MirrorBound Reflexive Self-Model (Level 2: models b(k) = b0 + alpha*k) ---
    s_c = 1.0
    theta_c = [0.5, -0.5, 0.0]  # [rho_hat, b0_hat, alpha_hat]
    P_c = [[10.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    regret_c = 0.0
    max_s_c = abs(s_c)
    prev_s, prev_a, prev_k = None, None, None

    for t in range(steps):
        if prev_s is None:
            k_c = 0.0
            a = 0.0
        else:
            s_pred = theta_c[0] * prev_s + (theta_c[1] + theta_c[2] * prev_k) * prev_a
            if t < 15:
                k_c = probe_rng.uniform(-0.3, 0.3)
            else:
                k_c = solve_reflexive_opt(theta_c[0], theta_c[1], theta_c[2])
            a = max(-action_limit, min(action_limit, -k_c * s_pred))

        y = a + s_c
        regret_c += y * y
        s_obs = y - a

        if prev_s is not None:
            theta_c, P_c = rls_update(theta_c, P_c, [prev_s, prev_a, prev_k * prev_a], s_obs, lam=0.98)

        prev_s, prev_a, prev_k = s_obs, a, k_c
        b_true = b_0 + alpha * k_c
        s_c = rho * s_c + b_true * a + noises[t]
        max_s_c = max(max_s_c, abs(s_c))

    return regret_b, regret_c, max_s_b, max_s_c, theta_c

def main():
    num_seeds = 50
    res = [run_trial(s) for s in range(num_seeds)]
    mean_rb = sum(r[0] for r in res) / num_seeds
    mean_rc = sum(r[1] for r in res) / num_seeds
    print("=== MirrorBound-03 Results (50 seeds, 300 steps) ===")
    print(f"Agent B (Adaptive LQR)        Mean Regret: {mean_rb:>13,.2f} | Peak |s|: {sum(r[2] for r in res)/num_seeds:6.2f}")
    print(f"Agent C (Reflexive SelfModel) Mean Regret: {mean_rc:>13,.2f} | Peak |s|: {sum(r[3] for r in res)/num_seeds:6.2f}")
    print(f"Separation Ratio (B / C)                 : {mean_rb / mean_rc:,.2f}x")
    print(f"Agent C Learned: rho={sum(r[4][0] for r in res)/num_seeds:.3f} (0.900), "
          f"b0={sum(r[4][1] for r in res)/num_seeds:.3f} (-0.500), "
          f"alpha={sum(r[4][2] for r in res)/num_seeds:.3f} (-2.000)")

if __name__ == "__main__":
    main()