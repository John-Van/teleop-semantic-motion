from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


def smoothstep(p):
    p = np.clip(p, 0.0, 1.0)
    return 10 * p**3 - 15 * p**4 + 6 * p**5


def build_human_trajectory(t):
    knots_t = np.array([0.0, 1.5, 3.0, 4.0, 6.0, 6.5, 9.5, t[-1]])
    knots_x = np.array([0.0, 0.20, 0.45, 0.45, 0.82, 0.74, 1.00, 1.00])
    x = np.interp(t, knots_t, knots_x)
    kernel = np.array([1, 2, 3, 2, 1], dtype=float)
    kernel /= kernel.sum()
    x = np.convolve(x, kernel, mode="same")
    x[0] = 0.0
    x[-1] = 1.0
    return np.clip(x, 0.0, 1.0)


def lowpass(prev, target, dt, tau):
    alpha = dt / (tau + dt)
    return prev + alpha * (target - prev)


def simulate(mode, t, dt, x_h, u_h):
    p_h = np.clip(x_h, 0.0, 1.0)
    p_fixed = np.clip(t / t[-1], 0.0, 1.0)
    x_ref_fixed = smoothstep(p_fixed)
    x_ref_sync = smoothstep(p_h)
    u_ref_fixed = np.gradient(x_ref_fixed, dt)
    u_ref_sync = np.gradient(x_ref_sync, dt)

    x_r = np.zeros_like(t)
    u_cmd = np.zeros_like(t)
    alpha_hist = np.zeros_like(t)

    alpha_prev = 0.0
    alpha_base = 0.65
    conf = 0.95
    k_cons = 12.0
    tau = 0.10

    for k in range(1, len(t)):
        if mode == "direct":
            alpha = 0.0
            u = u_h[k]
            p_ref = p_h[k]
            x_ref = x_h[k]
        elif mode == "nosync":
            x_ref = x_ref_fixed[k]
            p_ref = p_fixed[k]
            alpha_raw = alpha_base * conf * np.exp(-k_cons * abs(x_h[k] - x_ref))
            alpha = lowpass(alpha_prev, alpha_raw, dt, tau)
            u = alpha * u_ref_fixed[k] + (1.0 - alpha) * u_h[k]
        else:
            x_ref = x_ref_sync[k]
            p_ref = p_h[k]
            alpha_raw = alpha_base * conf * np.exp(-k_cons * abs(x_h[k] - x_ref))
            alpha = lowpass(alpha_prev, alpha_raw, dt, tau)
            u = alpha * u_ref_sync[k] + (1.0 - alpha) * u_h[k]

        x_r[k] = np.clip(x_r[k - 1] + u * dt, 0.0, 1.05)
        u_cmd[k] = u
        alpha_hist[k] = alpha
        alpha_prev = alpha

    p_ref_series = p_fixed if mode == "nosync" else p_h
    return x_r, u_cmd, alpha_hist, p_ref_series


def metrics(name, t, dt, x_h, x_r, u_cmd, p_h, p_ref, alpha):
    jerk = np.gradient(np.gradient(np.gradient(x_r, dt), dt), dt)
    return {
        "mode": name,
        "final_error": abs(1.0 - x_r[-1]),
        "human_deviation_rms": float(np.sqrt(np.mean((x_r - x_h) ** 2))),
        "smoothness_rms_jerk": float(np.sqrt(np.mean(jerk ** 2))),
        "control_variation": float(np.sum(np.abs(np.diff(u_cmd))) * dt),
        "phase_mismatch_mean": float(np.mean(np.abs(p_ref - p_h))),
        "phase_mismatch_max": float(np.max(np.abs(p_ref - p_h))),
        "mean_blending_weight": float(np.mean(alpha)),
    }


def main():
    outdir = Path(__file__).resolve().parent
    dt = 0.01
    t = np.arange(0.0, 10.0 + dt, dt)
    x_h = build_human_trajectory(t)
    u_h = np.gradient(x_h, dt)
    p_h = np.clip(x_h, 0.0, 1.0)

    results = {}
    rows = []
    for mode in ["direct", "nosync", "proposed"]:
        x_r, u_cmd, alpha, p_ref = simulate(mode, t, dt, x_h, u_h)
        results[mode] = {"x_r": x_r, "u_cmd": u_cmd, "alpha": alpha, "p_ref": p_ref}
        rows.append(metrics(mode, t, dt, x_h, x_r, u_cmd, p_h, p_ref, alpha))

    with open(outdir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig = plt.figure(figsize=(10, 11))
    ax1 = fig.add_subplot(3, 1, 1)
    ax1.plot(t, x_h, label="Human")
    ax1.plot(t, results["direct"]["x_r"], label="Direct")
    ax1.plot(t, results["nosync"]["x_r"], label="NoSync")
    ax1.plot(t, results["proposed"]["x_r"], label="Proposed")
    ax1.set_title("Trajectory comparison")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Position")
    ax1.legend()
    ax1.grid(True)

    ax2 = fig.add_subplot(3, 1, 2)
    ax2.plot(t, p_h, label="Human progress")
    ax2.plot(t, results["nosync"]["p_ref"], label="Fixed-clock reference")
    ax2.plot(t, results["proposed"]["p_ref"], label="Progress-synchronized reference")
    ax2.set_title("Reference progress")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Progress")
    ax2.legend()
    ax2.grid(True)

    ax3 = fig.add_subplot(3, 1, 3)
    ax3.plot(t, results["nosync"]["alpha"], label="NoSync")
    ax3.plot(t, results["proposed"]["alpha"], label="Proposed")
    ax3.set_title("Blending weight")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Alpha")
    ax3.legend()
    ax3.grid(True)

    fig.tight_layout()
    fig.savefig(outdir / "trajectory_comparison.png", dpi=180, bbox_inches="tight")

    fig2 = plt.figure(figsize=(10, 8))
    names = ["Direct", "NoSync", "Proposed"]
    final_error = [row["final_error"] for row in rows]
    human_dev = [row["human_deviation_rms"] for row in rows]
    smoothness = [row["smoothness_rms_jerk"] for row in rows]
    phase_mean = [row["phase_mismatch_mean"] for row in rows]

    ax = fig2.add_subplot(2, 2, 1)
    ax.bar(names, final_error)
    ax.set_title("Final error")
    ax.grid(True, axis="y")

    ax = fig2.add_subplot(2, 2, 2)
    ax.bar(names, human_dev)
    ax.set_title("Deviation from human input")
    ax.grid(True, axis="y")

    ax = fig2.add_subplot(2, 2, 3)
    ax.bar(names, smoothness)
    ax.set_title("Trajectory jerk RMS")
    ax.grid(True, axis="y")

    ax = fig2.add_subplot(2, 2, 4)
    ax.bar(names, phase_mean)
    ax.set_title("Mean phase mismatch")
    ax.grid(True, axis="y")

    fig2.tight_layout()
    fig2.savefig(outdir / "metric_summary.png", dpi=180, bbox_inches="tight")
    print("done")

if __name__ == "__main__":
    main()
