import numpy as np
import matplotlib.pyplot as plt


def wrap_angle(angle_rad: float) -> float:
    # Wrap any angle in radians into [-pi, pi]
    return float(np.arctan2(np.sin(angle_rad), np.cos(angle_rad)))


class WheelOdometry:

    def __init__(self, wheel_radius: float = 0.05, wheelbase: float = 0.30, 
                       ticks_per_rev: int = 1024, init_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)):

        self.wheel_radius = wheel_radius
        self.wheelbase = wheelbase
        self.ticks_per_rev = ticks_per_rev
        self.meters_per_tick = (2.0 * np.pi * wheel_radius) / ticks_per_rev

        self.x, self.y, self.theta = init_pose
        self.history = [init_pose]


    # converting encoder ticks to distances and pose
    def update_from_ticks(self, delta_ticks_left: int, delta_ticks_right: int) -> tuple[float, float, float]:
        # Update robot pose using incremental encoder tick counts
        delta_s_left = delta_ticks_left * self.meters_per_tick
        delta_s_right = delta_ticks_right * self.meters_per_tick
        return self.update_from_distances(delta_s_left, delta_s_right)


    # actual robot kinematics update using wheel distances
    def update_from_distances(self, delta_s_left: float, delta_s_right: float) -> tuple[float, float, float]:
        # Update robot pose from left and right wheel displacements (meters)
        delta_s = 0.5 * (delta_s_right + delta_s_left)
        dtheta = (delta_s_right - delta_s_left) / self.wheelbase

        # Midpoint (RK2) integration for accuracy along curved paths
        mid_theta = self.theta + 0.5 * dtheta
        self.x += delta_s * np.cos(mid_theta)
        self.y += delta_s * np.sin(mid_theta)
        self.theta = wrap_angle(self.theta + dtheta)

        pose = (self.x, self.y, self.theta)
        self.history.append(pose)
        return pose

    def get_trajectory(self) -> np.ndarray:
        # Return pose history as an (N, 3) array of [x, y, theta]
        return np.array(self.history)


# Generate (v, omega) velocity commands for a closed rounded-rectangle lap
# robot travels straight for 2.5 m, then turns 90 degrees, repeats 4 times to complete a lap
def build_closed_loop_commands(dt: float = 0.02, straight_dist: float = 2.5, turn_radius: float = 0.8, 
                               linear_speed: float = 0.5) -> list[tuple[float, float]]:
    
    commands = []

    # how many discrete dt steps to cover the straight and turning segments
    n_dt_straight = int(round((straight_dist / linear_speed) / dt))
    v_straight = straight_dist / (n_dt_straight * dt) # n_dt * dt = total time for straight segment

    turn_arc = 0.5 * np.pi * turn_radius
    n_dt_turn = int(round((turn_arc / linear_speed) / dt))
    omega_turn = (0.5 * np.pi) / (n_dt_turn * dt)
    v_turn = omega_turn * turn_radius

    for _ in range(4):
        # [(v_straight, 0.0)] * n_dt_straight creates a list repeating the straight command (omega = 0.0) for n_dt_straight ticks.
        commands.extend([(v_straight, 0.0)] * n_dt_straight)

        # [(v_turn, omega_turn)] * n_dt_turn creates a list repeating the curved-turn command for n_dt_turn ticks
        commands.extend([(v_turn, omega_turn)] * n_dt_turn)

    return commands


def run_simulation() -> None:
    dt = 0.02  # 50 Hz odometry update rate
    wheel_radius = 0.05      # 5 cm wheel radius
    wheelbase = 0.30         # 30 cm between wheels
    ticks_per_rev = 1024     # Quadrature encoder resolution

    # Realistic error sources for the noisy estimator
    slip_std = 0.02          # 2% random wheel slip per step
    right_radius_bias = 0.008  # +0.8% uncalibrated tire radius error on right wheel
    rng = np.random.default_rng(42)

    # Two trackers: quantized ideal encoders, noisy encoders
    ideal_odom = WheelOdometry(wheel_radius, wheelbase, ticks_per_rev)
    noisy_odom = WheelOdometry(wheel_radius, wheelbase, ticks_per_rev)

    ticks_per_meter = ticks_per_rev / (2.0 * np.pi * wheel_radius)

    # Fractional tick accumulators (models real encoders without losing sub-tick motion)
    ideal_acc_l = ideal_acc_r = 0.0
    ideal_prev_l = ideal_prev_r = 0

    noisy_acc_l = noisy_acc_r = 0.0
    noisy_prev_l = noisy_prev_r = 0

    commands = build_closed_loop_commands(dt=dt)

    for v, omega in commands:
        # Exact wheel displacements from commanded (v, omega)
        v_left = v - 0.5 * omega * wheelbase
        v_right = v + 0.5 * omega * wheelbase
        true_ds_l = v_left * dt
        true_ds_r = v_right * dt

        # Ideal quantized encoder ticks
        ideal_acc_l += true_ds_l * ticks_per_meter
        ideal_acc_r += true_ds_r * ticks_per_meter
        curr_l, curr_r = int(np.floor(ideal_acc_l)), int(np.floor(ideal_acc_r))
        ideal_odom.update_from_ticks(curr_l - ideal_prev_l, curr_r - ideal_prev_r)
        ideal_prev_l, ideal_prev_r = curr_l, curr_r

        # Noisy encoder ticks (wheel slip + slight right-wheel diameter mismatch)
        noisy_ds_l = true_ds_l * (1.0 + rng.normal(0.0, slip_std))
        noisy_ds_r = true_ds_r * (1.0 + right_radius_bias + rng.normal(0.0, slip_std))
        noisy_acc_l += noisy_ds_l * ticks_per_meter
        noisy_acc_r += noisy_ds_r * ticks_per_meter
        n_curr_l, n_curr_r = int(np.floor(noisy_acc_l)), int(np.floor(noisy_acc_r))
        noisy_odom.update_from_ticks(n_curr_l - noisy_prev_l, n_curr_r - noisy_prev_r)
        noisy_prev_l, noisy_prev_r = n_curr_l, n_curr_r

    # Extract trajectories
    ideal_traj = ideal_odom.get_trajectory()
    noisy_traj = noisy_odom.get_trajectory()
    times = np.arange(len(ideal_traj)) * dt

    # Compute drift over time
    pos_err_ideal = np.hypot(ideal_traj[:, 0] - ideal_traj[:, 0], ideal_traj[:, 1] - ideal_traj[:, 1])
    pos_err_noisy = np.hypot(noisy_traj[:, 0] - ideal_traj[:, 0], noisy_traj[:, 1] - ideal_traj[:, 1])
    yaw_err_noisy_deg = np.rad2deg(
        np.abs(np.arctan2(np.sin(noisy_traj[:, 2] - ideal_traj[:, 2]),
                          np.cos(noisy_traj[:, 2] - ideal_traj[:, 2])))
    )

    print(f"Final Ideal Odom   : x={ideal_traj[-1, 0]:+.3f} m, y={ideal_traj[-1, 1]:+.3f} m, "
          f"pos_err={pos_err_ideal[-1]:.4f} m")
    print(f"Final Noisy Odom   : x={noisy_traj[-1, 0]:+.3f} m, y={noisy_traj[-1, 1]:+.3f} m, "
          f"pos_err={pos_err_noisy[-1]:.3f} m, yaw_err={yaw_err_noisy_deg[-1]:.2f} deg")

    # Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left panel: 2D paths
    ax1.plot(ideal_traj[:, 0], ideal_traj[:, 1], "b--", linewidth=1.6, label="Ideal Encoder Odometry")
    ax1.plot(noisy_traj[:, 0], noisy_traj[:, 1], "r-", linewidth=1.8, alpha=0.85, label="Noisy Wheel Odometry")
    ax1.scatter(ideal_traj[0, 0], ideal_traj[0, 1], c="green", s=80, zorder=5, label="Start Point")
    ax1.scatter(noisy_traj[-1, 0], noisy_traj[-1, 1], c="red", marker="x", s=90, zorder=5, label="Noisy End")
    ax1.set_title("2D Trajectory: Ideal Odometry vs. Wheel Odometry")
    ax1.set_xlabel("X (meters)")
    ax1.set_ylabel("Y (meters)")
    ax1.set_aspect("equal")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best")

    # Right panel: Position & heading drift over time
    ax2.plot(times, pos_err_noisy, "r-", linewidth=1.8, label="Noisy Position Error (m)")
    ax2.plot(times, pos_err_ideal, "b--", linewidth=1.4, label="Ideal Quantization (Position) Error (m)")
    ax2.set_title("Cumulative Odometry Drift Over Time")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Position Error (meters)")
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2_yaw = ax2.twinx()
    ax2_yaw.plot(times, yaw_err_noisy_deg, linestyle=":", linewidth=1.8, label="Noisy Heading Error (deg)")
    ax2_yaw.set_ylabel("Heading Error (degrees)")

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_yaw.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_simulation()