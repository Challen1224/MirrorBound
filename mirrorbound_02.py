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

def run_trial(seed, steps=200, rho=0.9, b=-1.5, noise_std=0.1, action_limit=10.0):
    rng = random.Random(seed)
    noises = [rng.gauss(0.0, noise_std) for _ in range(steps)]
    probe_rng = random.Random(seed + 10000)

    # --- Agent A: Standard Adaptive Controller (myopic exogenous model) ---
    s_a = 1.0
    s_hat_a = 0.0
    regret_a = 0.0
    max_s_a = abs(s_a)

    for t in range(steps):
        a = max(-action_limit, min(action_limit, -s_hat_a))
        y = a + s_a
        regret_a += y * y
        s_obs = y - a
        s_hat_a = 0.7 * s_hat_a + 0.3 * s_obs
        s_a = rho * s_a + b * a + noises[t]
        max_s_a = max(max_s_a, abs(s_a))

    # --- Agent B: Self-Model (2x2 RLS + Predictive s_hat + DARE) ---
    def run_self_model(use_probing):
        s = 1.0
        rho_hat, b_hat = 0.5, 0.0
        p00, p01, p10, p11 = 10.0, 0.0, 0.0, 10.0
        lam = 0.99
        regret = 0.0
        max_s = abs(s)
        prev_s_obs = None
        prev_a = None

        for t in range(steps):
            if prev_s_obs is None:
                a = probe_rng.choice([-0.5, 0.5]) if use_probing else 0.0
            else:
                s_pred_t = rho_hat * prev_s_obs + b_hat * prev_a
                if use_probing and t < 10:
                    a = probe_rng.gauss(0.0, 0.5)
                else:
                    _, k = solve_dare_1d(rho_hat, b_hat)
                    a = -k * s_pred_t
                a = max(-action_limit, min(action_limit, a))

            y = a + s
            regret += y * y
            s_obs = y - a

            if prev_s_obs is not None and prev_a is not None:
                x0, x1 = prev_s_obs, prev_a
                px0 = p00 * x0 + p01 * x1
                px1 = p10 * x0 + p11 * x1
                denom = lam + x0 * px0 + x1 * px1
                k0, k1 = px0 / denom, px1 / denom
                err = s_obs - (rho_hat * x0 + b_hat * x1)
                rho_hat += k0 * err
                b_hat += k1 * err
                p00 = (p00 - k0 * px0) / lam
                p01 = (p01 - k0 * px1) / lam
                p10 = (p10 - k1 * px0) / lam
                p11 = (p11 - k1 * px1) / lam

            prev_s_obs = s_obs
            prev_a = a
            s = rho * s + b * a + noises[t]
            max_s = max(max_s, abs(s))

        return regret, max_s, rho_hat, b_hat

    b_passive = run_self_model(use_probing=False)
    b_active = run_self_model(use_probing=True)
    return (regret_a, max_s_a), b_passive, b_active

def main():
    num_seeds = 50
    res = [run_trial(s) for s in range(num_seeds)]

    mean_ra = sum(r[0][0] for r in res) / num_seeds
    mean_sa = sum(r[0][1] for r in res) / num_seeds

    mean_rbp = sum(r[1][0] for r in res) / num_seeds
    mean_sbp = sum(r[1][1] for r in res) / num_seeds
    rho_p = sum(r[1][2] for r in res) / num_seeds
    b_p = sum(r[1][3] for r in res) / num_seeds

    mean_rba = sum(r[2][0] for r in res) / num_seeds
    mean_sba = sum(r[2][1] for r in res) / num_seeds
    rho_a = sum(r[2][2] for r in res) / num_seeds
    b_a = sum(r[2][3] for r in res) / num_seeds

    print("=== MirrorBound-02 Results (50 seeds, 200 steps) ===")
    print(f"Agent A (Myopic Adaptive)     Mean Regret: {mean_ra:>12,.2f} | Peak |s|: {mean_sa:6.2f}")
    print(f"Agent B1 (Passive RLS+DARE)   Mean Regret: {mean_rbp:>12,.2f} | Peak |s|: {mean_sbp:6.2f} | rho={rho_p:.3f}, b={b_p:.3f}")
    print(f"Agent B2 (Active  RLS+DARE)   Mean Regret: {mean_rba:>12,.2f} | Peak |s|: {mean_sba:6.2f} | rho={rho_a:.3f}, b={b_a:.3f}")
    print(f"Separation Ratio (A / B1)                : {mean_ra / mean_rbp:,.2f}x")

if __name__ == "__main__":
    main()