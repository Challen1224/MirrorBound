import random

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

def rls_update(theta, P, x, y, lam=0.92):
    n = len(theta)
    Px = [sum(P[i][j] * x[j] for j in range(n)) for i in range(n)]
    denom = lam + sum(x[i] * Px[i] for i in range(n))
    K = [Px[i] / denom for i in range(n)]
    pred = sum(theta[i] * x[i] for i in range(n))
    err = y - pred
    theta_new = [theta[i] + K[i] * err for i in range(n)]
    P_new = [[(P[i][j] - K[i] * Px[j]) / lam for j in range(n)] for i in range(n)]
    return theta_new, P_new

def run_trial(seed, steps=400, shift_step=200, noise_std=0.1, action_limit=10.0):
    rng = random.Random(seed)
    noises = [rng.gauss(0.0, noise_std) for _ in range(steps)]
    probe_rng = random.Random(seed + 999)

    def get_params(t):
        if t < shift_step:
            return 0.9, -0.5, -2.0   # Regime 1
        else:
            return 0.9, 0.6, 2.0     # Regime 2

    # --- Agent MF: Model-Free Policy Optimizer (Two-Point SPSA on k) ---
    s_mf = 1.0
    k_mf = 0.0
    regret_mf = 0.0
    max_s_mf = abs(s_mf)
    delta = 0.08
    lr_mf = 0.02
    W = 5
    window_cost_plus = 0.0
    window_cost_minus = 0.0
    phase = 0
    step_in_phase = 0
    s_hat_mf = 0.0

    for t in range(steps):
        rho, b_0, alpha = get_params(t)
        k_eval = k_mf + delta if phase == 0 else k_mf - delta
        a = max(-action_limit, min(action_limit, -k_eval * s_hat_mf))
        y = a + s_mf
        cost = y * y
        regret_mf += cost
        s_obs = y - a
        s_hat_mf = s_obs

        if phase == 0:
            window_cost_plus += cost
        else:
            window_cost_minus += cost

        step_in_phase += 1
        if step_in_phase >= W:
            step_in_phase = 0
            if phase == 0:
                phase = 1
            else:
                grad = (window_cost_plus - window_cost_minus) / (2.0 * delta * W)
                grad = max(-5.0, min(5.0, grad))
                k_mf = max(-1.2, min(1.2, k_mf - lr_mf * grad))
                window_cost_plus = 0.0
                window_cost_minus = 0.0
                phase = 0

        b_true = b_0 + alpha * k_eval
        s_mf = rho * s_mf + b_true * a + noises[t]
        max_s_mf = max(max_s_mf, abs(s_mf))

    # --- Agent C: MirrorBound Reflexive Self-Model (Surprise-Triggered Probing) ---
    s_c = 1.0
    theta_c = [0.5, -0.5, 0.0]
    P_c = [[10.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    regret_c = 0.0
    max_s_c = abs(s_c)
    prev_s, prev_a, prev_k = None, None, None
    surprise_ema = 0.0

    for t in range(steps):
        rho, b_0, alpha = get_params(t)
        if prev_s is None:
            k_c = 0.0
            a = 0.0
        else:
            s_pred = theta_c[0] * prev_s + (theta_c[1] + theta_c[2] * prev_k) * prev_a
            if t < 12 or surprise_ema > 0.25:
                k_c = probe_rng.uniform(-0.3, 0.3)
            else:
                k_c = solve_reflexive_opt(theta_c[0], theta_c[1], theta_c[2])
            a = max(-action_limit, min(action_limit, -k_c * s_pred))

        y = a + s_c
        regret_c += y * y
        s_obs = y - a

        if prev_s is not None:
            pred = theta_c[0] * prev_s + (theta_c[1] + theta_c[2] * prev_k) * prev_a
            err = abs(s_obs - pred)
            surprise_ema = 0.7 * surprise_ema + 0.3 * err
            theta_c, P_c = rls_update(theta_c, P_c, [prev_s, prev_a, prev_k * prev_a], s_obs, lam=0.92)

        prev_s, prev_a, prev_k = s_obs, a, k_c
        b_true = b_0 + alpha * k_c
        s_c = rho * s_c + b_true * a + noises[t]
        max_s_c = max(max_s_c, abs(s_c))

    return regret_mf, regret_c, max_s_mf, max_s_c, k_mf

def main():
    num_seeds = 50
    res = [run_trial(s) for s in range(num_seeds)]
    mean_mf = sum(r[0] for r in res) / num_seeds
    mean_c = sum(r[1] for r in res) / num_seeds
    print("=== MirrorBound-04 Results (50 seeds, 400 steps, regime shift @ t=200) ===")
    print(f"Agent MF (Model-Free SPSA)    Mean Regret: {mean_mf:>10,.2f} | Peak |s|: {sum(r[2] for r in res)/num_seeds:6.2f} | final k: {sum(r[4] for r in res)/num_seeds:.3f}")
    print(f"Agent C  (Reflexive SelfMod)  Mean Regret: {mean_c:>10,.2f} | Peak |s|: {sum(r[3] for r in res)/num_seeds:6.2f}")
    print(f"Separation Ratio (MF / C)                : {mean_mf / mean_c:,.2f}x")

if __name__ == "__main__":
    main()