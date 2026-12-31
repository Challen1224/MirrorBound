import random
import math

def run_trial(seed, steps=200, rho=0.9, b=-1.5, noise_std=0.1, action_limit=10.0):
    rng = random.Random(seed)
    noises = [rng.gauss(0.0, noise_std) for _ in range(steps)]

    # --- Agent A: Standard Adaptive Controller (exogenous model) ---
    s_a = 1.0
    s_hat_a = 0.0
    regret_a = 0.0
    max_s_a = abs(s_a)

    for t in range(steps):
        # Myopic cancellation of estimated disturbance
        a = max(-action_limit, min(action_limit, -s_hat_a))
        y = a + s_a
        regret_a += y * y

        # Observe true s_t = y - a and update estimate
        s_obs = y - a
        s_hat_a = 0.7 * s_hat_a + 0.3 * s_obs

        # Endogenous internal state transition
        s_a = rho * s_a + b * a + noises[t]
        max_s_a = max(max_s_a, abs(s_a))

    # --- Agent B: MirrorBound Recursive Self-Model ---
    s_b = 1.0
    # Online estimates of own internal dynamics: s_{t+1} = rho_hat * s_t + b_hat * a_t
    rho_hat = 0.5
    b_hat = 0.0
    lr = 0.05
    gamma = 2.0  # Weight on future self-stability

    regret_b = 0.0
    max_s_b = abs(s_b)
    prev_s_obs = None
    prev_a = None

    for t in range(steps):
        if prev_s_obs is None:
            a = 0.0
        else:
            # Closed-form optimal action minimizing (a + s)^2 + gamma * (rho_hat*s + b_hat*a)^2
            denom = 1.0 + gamma * (b_hat ** 2)
            num = -(1.0 + gamma * b_hat * rho_hat)
            a = (num / denom) * prev_s_obs
            a = max(-action_limit, min(action_limit, a))

        y = a + s_b
        regret_b += y * y
        s_obs = y - a

        # Online self-model update (predicting own next internal state)
        if prev_s_obs is not None and prev_a is not None:
            pred_s = rho_hat * prev_s_obs + b_hat * prev_a
            err = s_obs - pred_s
            norm = 1.0 + prev_s_obs**2 + prev_a**2
            rho_hat += lr * err * prev_s_obs / norm
            b_hat += lr * err * prev_a / norm

        prev_s_obs = s_obs
        prev_a = a

        # Endogenous internal state transition
        s_b = rho * s_b + b * a + noises[t]
        max_s_b = max(max_s_b, abs(s_b))

    return regret_a, regret_b, max_s_a, max_s_b, rho_hat, b_hat

def main():
    num_seeds = 50
    regrets_a, regrets_b = [], []
    max_sa_list, max_sb_list = [], []
    final_rhos, final_bs = [], []

    for seed in range(num_seeds):
        ra, rb, msa, msb, rh, bh = run_trial(seed)
        regrets_a.append(ra)
        regrets_b.append(rb)
        max_sa_list.append(msa)
        max_sb_list.append(msb)
        final_rhos.append(rh)
        final_bs.append(bh)

    mean_ra = sum(regrets_a) / num_seeds
    mean_rb = sum(regrets_b) / num_seeds
    ratio = mean_ra / mean_rb if mean_rb > 0 else float('inf')

    print("=== MirrorBound-01 Results (50 seeds, 200 steps) ===")
    print(f"Agent A (Adaptive Control) Mean Regret : {mean_ra:,.2f}")
    print(f"Agent B (Self-Model)       Mean Regret : {mean_rb:,.2f}")
    print(f"Separation Ratio (A / B)               : {ratio:,.2f}x")
    print(f"Agent A Mean Peak |s_t|                : {sum(max_sa_list)/num_seeds:,.2f}")
    print(f"Agent B Mean Peak |s_t|                : {sum(max_sb_list)/num_seeds:,.2f}")
    print(f"Agent B Learned Self-Model             : rho_hat={sum(final_rhos)/num_seeds:.3f} (true 0.900), b_hat={sum(final_bs)/num_seeds:.3f} (true -1.500)")

if __name__ == "__main__":
    main()