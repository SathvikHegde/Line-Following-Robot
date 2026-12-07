import numpy as np
import matplotlib.pyplot as plt


def build_track(ds: float = 0.002) -> np.ndarray:
    """
    Build a 2D track centerline (meters) containing:
      1. Start straight
      2. Smooth C1 S-curve (two opposing 90-deg circular arcs, R = 0.25 m)
      3. Mid straight
      4. Sharp 90-deg right turn
      5. Finish straight
    """
    segments = []

    # 1. Start straight: (0.00, 0.00) -> (0.35, 0.00)
    n1 = int(0.35 / ds)
    segments.append(np.column_stack([np.linspace(0.0, 0.35, n1, endpoint=False), np.zeros(n1)]))

    # 2. S-curve part A (90-deg left turn): center (0.35, 0.25), R = 0.25 m
    r = 0.25
    arc_len = 0.5 * np.pi * r
    n2 = int(arc_len / ds)
    a1 = np.linspace(-np.pi / 2, 0.0, n2, endpoint=False)
    segments.append(np.column_stack([0.35 + r * np.cos(a1), 0.25 + r * np.sin(a1)]))

    # 3. S-curve part B (90-deg right turn): center (0.85, 0.25), R = 0.25 m
    a2 = np.linspace(np.pi, np.pi / 2, n2, endpoint=False)
    segments.append(np.column_stack([0.85 + r * np.cos(a2), 0.25 + r * np.sin(a2)]))

    # 4. Mid straight: (0.85, 0.50) -> (1.35, 0.50)
    n4 = int(0.50 / ds)
    segments.append(np.column_stack([np.linspace(0.85, 1.35, n4, endpoint=False), np.full(n4, 0.50)]))

    # 5. Sharp 90-deg right turn + finish straight: (1.35, 0.50) -> (1.35, -0.15)
    n5 = int(0.65 / ds) + 1
    segments.append(np.column_stack([np.full(n5, 1.35), np.linspace(0.50, -0.15, n5)]))

    return np.vstack(segments)


def simulate_robot(
    track: np.ndarray,
    kp: float,
    ki: float,
    kd: float,
    v_base: float = 0.58,
    max_time: float = 5.5,
    dt: float = 0.005,
) -> dict:
    """
    Simulate a 2-wheel differential-drive robot with a 5-IR sensor bar
    and first-order DC motor lag (tau_m = 0.06 s).
    """
    # Chassis & motor parameters (matching Section 3 sizing)
    wheel_track = 0.120       # Wheel-to-wheel track width L (m)
    sensor_offset = 0.080     # Sensor bar look-ahead distance d (m)
    v_max = 1.021             # 300 RPM with 65 mm wheels (m/s)
    tau_m = 0.060             # First-order motor/drivetrain lag (s)

    # 5-IR sensor geometry: 15 mm center-to-center pitch
    sensor_lateral = np.array([-0.030, -0.015, 0.0, 0.015, 0.030])  # Left to Right (m)
    sensor_weights = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    sensor_sigma = 0.0085     # Gaussian reflectance width for a 20 mm black line

    # Initial state (small 12 mm lateral offset to excite transient response)
    x, y, theta = 0.0, 0.012, 0.0
    v_l, v_r = v_base, v_base

    integral = 0.0
    prev_error = None
    last_valid_error = 0.0

    # History buffers
    t_hist, x_hist, y_hist = [], [], []
    err_hist, cte_hist, u_hist = [], [], []

    steps = int(max_time / dt)
    alpha = dt / (tau_m + dt)

    for step in range(steps):
        t = step * dt

        # World coordinates of the 5 IR sensors
        bar_x = x + sensor_offset * np.cos(theta)
        bar_y = y + sensor_offset * np.sin(theta)
        sx = bar_x + sensor_lateral * np.sin(theta)
        sy = bar_y - sensor_lateral * np.cos(theta)
        sensors_xy = np.column_stack([sx, sy])

        # Shortest distance from each sensor to track centerline
        diff = sensors_xy[:, None, :] - track[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=2)).min(axis=1)

        # Simulated analog IR reflectance (0 = white floor, 1 = black line)
        readings = np.exp(-0.5 * (dists / sensor_sigma) ** 2)
        readings[readings < 0.05] = 0.0

        # Weighted-average position calculation + line-loss recovery
        total_w = readings.sum()
        if total_w > 0.05:
            error = float(np.dot(sensor_weights, readings) / total_w)
            last_valid_error = error
        else:
            error = float(np.sign(last_valid_error) * 2.5) if last_valid_error != 0 else 0.0

        # Discrete PID update
        if prev_error is None:
            derivative = 0.0
        else:
            derivative = (error - prev_error) / dt
        prev_error = error

        integral = float(np.clip(integral + error * dt, -1.5, 1.5))  # Anti-windup
        u = kp * error + ki * integral + kd * derivative

        # Differential-drive speed commands clamped to motor limits
        v_l_cmd = float(np.clip(v_base + u, -v_max, v_max))
        v_r_cmd = float(np.clip(v_base - u, -v_max, v_max))

        # Apply first-order motor actuator lag
        v_l += alpha * (v_l_cmd - v_l)
        v_r += alpha * (v_r_cmd - v_r)

        # Cross-track error at robot axle center (mm)
        axle_cte_mm = float(np.hypot(track[:, 0] - x, track[:, 1] - y).min() * 1000.0)

        t_hist.append(t)
        x_hist.append(x)
        y_hist.append(y)
        err_hist.append(error)
        cte_hist.append(axle_cte_mm)
        u_hist.append(u)

        # Integrate differential-drive kinematics
        v = 0.5 * (v_l + v_r)
        omega = (v_r - v_l) / wheel_track
        x += v * np.cos(theta) * dt
        y += v * np.sin(theta) * dt
        theta += omega * dt

        # Stop once the robot crosses the finish line
        if x > 1.15 and y < -0.12:
            break

    return {
        "t": np.array(t_hist),
        "x": np.array(x_hist),
        "y": np.array(y_hist),
        "error": np.array(err_hist),
        "cte_mm": np.array(cte_hist),
        "u": np.array(u_hist),
    }


def main():
    track = build_track()

    # Run P-only vs. Tuned PID
    p_only = simulate_robot(track, kp=0.55, ki=0.0, kd=0.0)
    tuned_pid = simulate_robot(track, kp=0.55, ki=0.02, kd=0.045)
    #tuned_pid = simulate_robot(track, kp=1.0, ki=0.0001, kd=0.1)

    # Print quantitative performance metrics
    for name, res in [("P-Only", p_only), ("Tuned PID", tuned_pid)]:
        rms = np.sqrt(np.mean(res["cte_mm"] ** 2))
        peak = np.max(res["cte_mm"])
        print(
            f"{name:10s} | Finish: {res['t'][-1]:.2f} s | "
            f"RMS Cross-Track Error: {rms:5.1f} mm | Max Overshoot: {peak:5.1f} mm"
        )

    # Create 3-panel comparison plot
    fig = plt.figure(figsize=(13, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0])

    # Panel 1: Top-down track & robot trajectories
    ax_map = fig.add_subplot(gs[0, :])
    ax_map.plot(track[:, 0], track[:, 1], color="#1e1e1e", lw=7, alpha=0.85, label="20 mm Black Track")
    ax_map.plot(p_only["x"], p_only["y"], color="#d62728", lw=2.0, ls="--", label="P-Only (Kp=0.55)")
    ax_map.plot(tuned_pid["x"], tuned_pid["y"], color="#1f77b4", lw=2.4, label="Tuned PID (Kp=0.55, Ki=0.02, Kd=0.045)")
    ax_map.annotate("S-Curve", xy=(0.60, 0.25), xytext=(0.45, 0.43),
                    arrowprops=dict(arrowstyle="->", color="#444"), fontsize=10, fontweight="bold")
    ax_map.annotate("Sharp 90° Turn", xy=(1.35, 0.50), xytext=(1.02, 0.58),
                    arrowprops=dict(arrowstyle="->", color="#444"), fontsize=10, fontweight="bold")
    ax_map.set_title("2-Wheel Robot Path Tracking: P-Only vs. Tuned PID", fontsize=13, fontweight="bold")
    ax_map.set_xlabel("X Position (m)")
    ax_map.set_ylabel("Y Position (m)")
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.grid(True, linestyle=":", alpha=0.6)
    ax_map.legend(loc="lower left")

    # Panel 2: Weighted IR sensor error vs. time
    ax_err = fig.add_subplot(gs[1, 0])
    ax_err.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax_err.plot(p_only["t"], p_only["error"], color="#d62728", alpha=0.85, lw=1.6, label="P-Only")
    ax_err.plot(tuned_pid["t"], tuned_pid["error"], color="#1f77b4", lw=1.8, label="Tuned PID")
    ax_err.set_title("Weighted 5-IR Sensor Error vs. Time", fontsize=11, fontweight="bold")
    ax_err.set_xlabel("Time (s)")
    ax_err.set_ylabel("Normalized Sensor Error (-2 to +2)")
    ax_err.grid(True, linestyle=":", alpha=0.6)
    ax_err.legend()

    # Panel 3: Cross-track error (mm) vs. time
    ax_cte = fig.add_subplot(gs[1, 1])
    ax_cte.plot(p_only["t"], p_only["cte_mm"], color="#d62728", alpha=0.85, lw=1.6, label="P-Only")
    ax_cte.plot(tuned_pid["t"], tuned_pid["cte_mm"], color="#1f77b4", lw=1.8, label="Tuned PID")
    ax_cte.set_title("Chassis Cross-Track Error vs. Time", fontsize=11, fontweight="bold")
    ax_cte.set_xlabel("Time (s)")
    ax_cte.set_ylabel("Distance from Centerline (mm)")
    ax_cte.grid(True, linestyle=":", alpha=0.6)
    ax_cte.legend()

    plt.savefig("pid_comparison.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()