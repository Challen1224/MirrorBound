import random
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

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
    best_k, best_cost = 0.0, float("inf")
    for i in range(-300, 301):
        k = i / 200.0
        b_eff = b0_hat + alpha_hat * k
        pole = rho_hat - b_eff * k
        if abs(pole) < 0.98:
            cost = ((1.0 - k) ** 2) / (1.0 - pole ** 2)
            if cost < best_cost:
                best_cost, best_k = cost, k
    return best_k

def rls_update(theta, P, x, y, lam=0.92):
    n = len(theta)
    Px = [sum(P[i][j] * x[j] for j in range(n)) for i in range(n)]
    denom = lam + sum(x[i] * Px[i] for i in range(n))
    K = [Px[i] / denom for i in range(n)]
    err = y - sum(theta[i] * x[i] for i in range(n))
    theta_new = [theta[i] + K[i] * err for i in range(n)]
    P_new = [[(P[i][j] - K[i] * Px[j]) / lam for j in range(n)] for i in range(n)]
    return theta_new, P_new

# ---------------------------------------------------------
# Figure 1: Cobweb Divergence Phase Portrait
# ---------------------------------------------------------
def make_fig1():
    rho, b0, alpha = 0.9, -0.5, -2.0
    ks = [i / 200.0 for i in range(-120, 241)]
    Ts = [solve_dare_1d(rho, b0 + alpha * k)[1] for k in ks]

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot(ks, Ts, color="#1f77b4", lw=2.2, label=r"$T(k) = \mathrm{DARE}(\rho, b_0 + \alpha k)$")
    ax.plot(ks, ks, color="#555555", ls="--", lw=1.2, label=r"$T(k) = k$")

    # Cobweb trace starting near k = -0.10
    k = -0.10
    cx, cy = [k], [k]
    for _ in range(8):
        k_next = solve_dare_1d(rho, b0 + alpha * k)[1]
        cx.extend([k, k_next])
        cy.extend([k_next, k_next])
        k = k_next
    ax.plot(cx, cy, color="#d62728", lw=1.5, alpha=0.85, label="Level-1 Cobweb Trajectory")

    # Mark unstable fixed point & Level-2 optimum
    ax.scatter([-0.1245], [-0.1245], color="#d62728", s=55, zorder=5, label=r"Unstable $k_{\mathrm{eq}} = -0.125$ ($|T'|=5.02$)")
    ax.scatter([-0.0630], [-0.0630], color="#2ca02c", marker="D", s=55, zorder=5, label=r"Level-2 Optimum $k^* = -0.063$")

    ax.set_xlim(-0.6, 1.2)
    ax.set_ylim(-0.6, 1.2)
    ax.set_xlabel(r"Current Policy Gain $k_t$")
    ax.set_ylabel(r"Level-1 Best-Response Gain $T(k_t)$")
    ax.set_title("MirrorBound-03: Level-1 Cobweb Instability")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("fig1_cobweb.pdf")
    plt.savefig("fig1_cobweb.png", dpi=200)
    plt.close()

# ---------------------------------------------------------
# Figure 2: Run 05 Phase-Transition Sweep
# ---------------------------------------------------------
def make_fig2():
    alphas = [0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.5, -2.0]
    l1_regrets = [19.88, 22.93, 351193.21, 1250762.10, 1753558.18, 2900413.64, 7540594.24, 9376736.85]
    l2_regrets = [19.27, 19.30, 20.66, 21.37, 22.19, 23.82, 25.74, 29.75]
    abs_alphas = [abs(a) for a in alphas]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(abs_alphas, l1_regrets, "o-", color="#d62728", lw=2.2, ms=6, label="Level 1 (Adaptive LQR)")
    ax.plot(abs_alphas, l2_regrets, "s-", color="#2ca02c", lw=2.2, ms=6, label="Level 2 (MirrorBound Self-Model)")

    ax.axvline(0.4, color="#ff7f0e", ls=":", lw=1.6, label=r"Subcritical Basin Collapse ($|\alpha|=0.4$)")
    ax.axvline(0.8, color="#9467bd", ls="--", lw=1.6, label=r"Supercritical Bifurcation ($|T'|>1$)")

    ax.set_yscale("log")
    ax.set_xlabel(r"Reflexivity Strength $|\alpha|$ (with $\alpha \leq 0$)")
    ax.set_ylabel("Mean Cumulative Regret (log scale)")
    ax.set_title("MirrorBound-05: Reflexive Phase Transition (20 Seeds)")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.grid(True, which="both", alpha=0.2)
    plt.tight_layout()
    plt.savefig("fig2_phase_transition.pdf")
    plt.savefig("fig2_phase_transition.png", dpi=200)
    plt.close()

# ---------------------------------------------------------
# Figure 3: Run 04 Regime-Shift Cumulative Regret Curves
# ---------------------------------------------------------
def make_fig3():
    steps, shift_step, seeds = 400, 200, 30
    cum_mf = [0.0] * steps
    cum_c = [0.0] * steps

    for seed in range(seeds):
        rng = random.Random(seed)
        noises = [rng.gauss(0.0, 0.1) for _ in range(steps)]
        probe_rng = random.Random(seed + 999)

        # Agent MF (SPSA)
        s, k, reg, s_hat = 1.0, 0.0, 0.0, 0.0
        wp, wm, phase, sip = 0.0, 0.0, 0, 0
        for t in range(steps):
            rho, b0, alpha = (0.9, -0.5, -2.0) if t < shift_step else (0.9, 0.6, 2.0)
            k_ev = k + 0.08 if phase == 0 else k - 0.08
            a = max(-10.0, min(10.0, -k_ev * s_hat))
            y = a + s
            reg += y * y
            cum_mf[t] += reg / seeds
            s_hat = y - a
            if phase == 0: wp += y * y
            else: wm += y * y
            sip += 1
            if sip >= 5:
                sip = 0
                if phase == 0: phase = 1
                else:
                    grad = max(-5.0, min(5.0, (wp - wm) / (2.0 * 0.08 * 5)))
                    k = max(-1.2, min(1.2, k - 0.02 * grad))
                    wp, wm, phase = 0.0, 0.0, 0
            s = rho * s + (b0 + alpha * k_ev) * a + noises[t]

        # Agent C (MirrorBound)
        s, reg, surprise = 1.0, 0.0, 0.0
        theta = [0.5, -0.5, 0.0]
        P = [[10.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        prev_s, prev_a, prev_k = None, None, None
        for t in range(steps):
            rho, b0, alpha = (0.9, -0.5, -2.0) if t < shift_step else (0.9, 0.6, 2.0)
            if prev_s is None:
                kc, a = 0.0, 0.0
            else:
                s_pred = theta[0] * prev_s + (theta[1] + theta[2] * prev_k) * prev_a
                kc = probe_rng.uniform(-0.3, 0.3) if (t < 12 or surprise > 0.25) else solve_reflexive_opt(*theta)
                a = max(-10.0, min(10.0, -kc * s_pred))
            y = a + s
            reg += y * y
            cum_c[t] += reg / seeds
            s_obs = y - a
            if prev_s is not None:
                pred = theta[0] * prev_s + (theta[1] + theta[2] * prev_k) * prev_a
                surprise = 0.7 * surprise + 0.3 * abs(s_obs - pred)
                theta, P = rls_update(theta, P, [prev_s, prev_a, prev_k * prev_a], s_obs, lam=0.92)
            prev_s, prev_a, prev_k = s_obs, a, kc
            s = rho * s + (b0 + alpha * kc) * a + noises[t]

    ts = list(range(steps))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(ts, cum_mf, color="#d62728", lw=2.2, label="Model-Free SPSA")
    ax.plot(ts, cum_c, color="#2ca02c", lw=2.2, label="Level 2 (MirrorBound Self-Model)")
    ax.axvline(shift_step, color="#333333", ls="--", lw=1.4, label="Regime Shift ($t = 200$)")

    ax.set_yscale("log")
    ax.set_xlabel("Time Step $t$")
    ax.set_ylabel("Mean Cumulative Regret (log scale)")
    ax.set_title("MirrorBound-04: Regime-Shift Recovery (30 Seeds)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(True, which="both", alpha=0.2)
    plt.tight_layout()
    plt.savefig("fig3_regime_shift.pdf")
    plt.savefig("fig3_regime_shift.png", dpi=200)
    plt.close()

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated fig1_cobweb, fig2_phase_transition, and fig3_regime_shift (.pdf and .png)")