''' THIS PROGRAM IS USED TO SIMULATE THE DIFFERENTIAL DRIVE ROBOT IN 2D SPACE
AND TRACKING ITS ICC DURING THE SIMULATION '''


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon


class DiffDriveRobot:
    """2D kinematic model of a differential-drive mobile robot."""

    def __init__(self, wheel_radius=0.05, wheel_base=0.30, init_pose=(0.0, 0.0, 0.0)):
        self.r = wheel_radius                           # Wheel radius [m]
        self.L = wheel_base                             # Wheel track width [m]
        self.state = np.array(init_pose, dtype=float)   # [x, y, theta]
        self.history = [self.state.copy()]

    def forward_kinematics(self, w_l, w_r):
        """Map wheel angular velocities [rad/s] -> body twist (v [m/s], omega [rad/s])."""
        v = 0.5 * self.r * (w_r + w_l)
        omega = (self.r / self.L) * (w_r - w_l)
        return v, omega

    def inverse_kinematics(self, v, omega):
        """Map desired body twist (v, omega) -> wheel angular velocities (w_l, w_r)."""
        w_l = (v - 0.5 * self.L * omega) / self.r
        w_r = (v + 0.5 * self.L * omega) / self.r
        return w_l, w_r

    def _state_derivative(self, state, w_l, w_r):
        """Compute world-frame state derivative [dx/dt, dy/dt, dtheta/dt]."""
        _, _, theta = state
        v, omega = self.forward_kinematics(w_l, w_r)
        return np.array([
            v * np.cos(theta),
            v * np.sin(theta),
            omega,
        ])

    def step(self, w_l, w_r, dt):
        """Advance pose by dt [s] using RK4 integration."""
        k1 = self._state_derivative(self.state, w_l, w_r)
        k2 = self._state_derivative(self.state + 0.5 * dt * k1, w_l, w_r)
        k3 = self._state_derivative(self.state + 0.5 * dt * k2, w_l, w_r)
        k4 = self._state_derivative(self.state + dt * k3, w_l, w_r)

        # state (x, y, θ) at next time step (t+dt)
        self.state = self.state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Wrap heading angle to [-pi, pi]
        self.state[2] = np.arctan2(np.sin(self.state[2]), np.cos(self.state[2]))
        self.history.append(self.state.copy())
        return self.history

    def ICC(self, state, w_l, w_r, dt):
        x, y, theta = state
        v, omega = self.forward_kinematics(w_l, w_r)
        dtheta = omega * dt

        x_next = x + v * dt * (np.sinc(dtheta / (2.0 * np.pi))) * np.cos(theta + dtheta / 2.0)
        y_next = y + v * dt * (np.sinc(dtheta / (2.0 * np.pi))) * np.sin(theta + dtheta / 2.0)
        theta_next = np.arctan2(np.sin(theta + dtheta), np.cos(theta + dtheta))

        self.state = np.array([x_next, y_next, theta_next])
        self.history.append(self.state.copy())

        if abs(omega) < 1e-6:
            icc = np.array([np.nan, np.nan])
        else:
            R_turn = v / omega
            ICC_x = x - R_turn * np.sin(theta) # wrt world frame
            ICC_y = y + R_turn * np.cos(theta) # wrt world frame
            icc = np.array([ICC_x, ICC_y])

        return self.history, icc

def velocity_profile(t):
    """
    Open-loop wheel velocity schedule returning (w_left, w_right) [rad/s].
    Swap this out for a closed-loop controller (PID, Pure Pursuit, DWA, etc.).
    """
    if t < 3.0:
        return 8.0, 8.0        # Straight forward
    elif t < 7.0:
        return 5.0, 9.0        # Curve left (w_r > w_l)
    elif t < 9.0:
        return -4.0, 4.0       # Rotate CCW in place
    elif t < 13.0:
        return 10.0, 6.0       # Curve right (w_l > w_r)
    else:
        return 0.0, 0.0        # Stop


def run_simulation():
    # 1. Configure robot & time discretization
    robot = DiffDriveRobot(wheel_radius=0.05, wheel_base=0.30, init_pose=(0.0, 0.0, 0.0))
    dt = 0.05
    total_time = 14.0
    times = np.arange(0.0, total_time, dt)

    # 2. Pre-simulate trajectory
    wheel_cmds = []
    icc_history = [] # to store ICC positions for visualization
    for t in times:
        w_l, w_r = velocity_profile(t)
        # robot.step(w_l, w_r, dt) # using RK4 integration
        _, icc = robot.ICC(robot.state, w_l, w_r, dt) # using ICC
        wheel_cmds.append((w_l, w_r))
        icc_history.append(icc)

    trajectory = np.array(robot.history)  # Shape: (N + 1, 3)
    icc_history = np.array(icc_history)   # Shape: (N, 2)

    # 3. Set up 2D Matplotlib animation
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Differential-Drive Robot 2D Simulation")

    margin = 0.6
    all_x = np.concatenate([trajectory[:, 0], icc_history[:, 0]])
    all_y = np.concatenate([trajectory[:, 1], icc_history[:, 1]])
    ax.set_xlim(np.nanmin(all_x) - margin, np.nanmax(all_x) + margin)
    ax.set_ylim(np.nanmin(all_y) - margin, np.nanmax(all_y) + margin)

    # Pentagonal chassis in body frame (+X forward, +Y left) so heading is obvious
    body_len, body_wid = 0.36, robot.L
    local_chassis = np.array([
        [ 0.50 * body_len,  0.0],             # Nose tip
        [ 0.20 * body_len,  0.5 * body_wid],  # Front-left
        [-0.50 * body_len,  0.5 * body_wid],  # Rear-left
        [-0.50 * body_len, -0.5 * body_wid],  # Rear-right
        [ 0.20 * body_len, -0.5 * body_wid],  # Front-right
    ])

    path_line, = ax.plot([], [], "b-", linewidth=2, label="Trajectory")
    icc_path, = ax.plot([], [], "r:", linewidth=1.5, label="ICC Path")
    icc_dot, = ax.plot([], [], "ro", markersize=6, label="Current ICC")
    radius_arm, = ax.plot([], [], "k--", linewidth=1.0, alpha=0.6)

    chassis_patch = Polygon(
        local_chassis, closed=True, facecolor="tab:orange", edgecolor="black", alpha=0.85
    )
    ax.add_patch(chassis_patch)
    hud_text = ax.text(
        0.02, 0.96, "", transform=ax.transAxes, va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )
    ax.legend(loc="lower right")

    def transform_chassis(x, y, theta):
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        return (local_chassis @ R.T) + np.array([x, y])

    def update(frame):
        x, y, theta = trajectory[frame]
        path_line.set_data(trajectory[:frame + 1, 0], trajectory[:frame + 1, 1])
        chassis_patch.set_xy(transform_chassis(x, y, theta))

        idx = min(frame, len(icc_history) - 1)
        icc_x, icc_y = icc_history[idx]

        # Plot ICC trail, active ICC dot, and axle-to-ICC radius arm
        icc_path.set_data(icc_history[:idx + 1, 0], icc_history[:idx + 1, 1])
        icc_dot.set_data([icc_x], [icc_y])
        radius_arm.set_data([x, icc_x], [y, icc_y])

        w_l, w_r = wheel_cmds[idx]
        hud_text.set_text(
            f"t = {frame * dt:4.2f} s\n"
            f"pose = ({x:5.2f}, {y:5.2f}, {np.degrees(theta):6.1f}°)\n"
            f"w_L = {w_l:5.1f} rad/s | w_R = {w_r:5.1f} rad/s"
        )
        return path_line, chassis_patch, icc_path, icc_dot, radius_arm, hud_text

    # Keep reference to `anim` so garbage collection does not kill the animation
    anim = FuncAnimation(fig, update, frames=len(trajectory), interval=dt * 1000, repeat=False)
    plt.show()


if __name__ == "__main__":
    run_simulation()