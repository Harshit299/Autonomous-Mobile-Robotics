''' THIS CODE FILTERS THE NOISE IN THE LIDAR SCAN DATA USING BILATERAL FILTERING AND KALMAN FILTERING '''

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


class Environment2D:
    """2D Occupancy Grid Environment (0 = free, 1 = obstacle)."""

    def __init__(self, width: float = 12.0, height: float = 10.0, resolution: float = 0.01):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.cols = int(np.ceil(width / resolution))
        self.rows = int(np.ceil(height / resolution))
        self.grid = np.zeros((self.rows, self.cols), dtype=np.uint8)

    def add_boundary_walls(self, thickness: float = 0.15) -> None:
        self.add_rectangle(0.0, 0.0, self.width, thickness)
        self.add_rectangle(0.0, self.height - thickness, self.width, thickness)
        self.add_rectangle(0.0, 0.0, thickness, self.height)
        self.add_rectangle(self.width - thickness, 0.0, thickness, self.height)

    def add_rectangle(self, x: float, y: float, w: float, h: float) -> None:
        c0 = max(0, int(np.floor(x / self.resolution)))
        c1 = min(self.cols, int(np.ceil((x + w) / self.resolution)))
        r0 = max(0, int(np.floor(y / self.resolution)))
        r1 = min(self.rows, int(np.ceil((y + h) / self.resolution)))
        self.grid[r0:r1, c0:c1] = 1

    def add_circle(self, cx: float, cy: float, radius: float) -> None:
        y_coords = (np.arange(self.rows) + 0.5) * self.resolution
        x_coords = (np.arange(self.cols) + 0.5) * self.resolution
        X, Y = np.meshgrid(x_coords, y_coords)
        self.grid[(X - cx) ** 2 + (Y - cy) ** 2 <= radius ** 2] = 1


class Lidar2D:
    """2D planar LiDAR simulator with ideal raycasting and Gaussian range noise."""

    def __init__(
        self,
        num_beams: int = 72,
        max_range: float = 6.0,
        fov_deg: float = 360.0,
        step_size: float = 0.025,
    ):

        self.num_beams = num_beams
        self.max_range = max_range
        self.fov_rad = np.deg2rad(fov_deg)
        self.step_size = step_size

    # ------------------------------------------------------------------
    # STEP 2: Ideal LiDAR Distance Calculation
    # ------------------------------------------------------------------
    def scan_ideal(
        self,
        env: Environment2D,
        robot_pose: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:

        rx, ry, theta = robot_pose

        # Different beam angles relative to robot heading
        if np.isclose(self.fov_rad, 2 * np.pi): # if FOV = 360 deg or ~360 deg

            # endpoint = False prevents duplicating the beam at 0 deg and 360 deg
            rel_angles = np.linspace(0.0, 2 * np.pi, self.num_beams, endpoint=False)
        else:
            rel_angles = np.linspace(-self.fov_rad / 2, self.fov_rad / 2, self.num_beams)

        world_angles = theta + rel_angles # heading of the robot is already taken into account

        steps = np.arange(self.step_size, self.max_range + 1e-9, self.step_size)

        # Pre-fills every beam with max_range
        ideal_ranges = np.full(self.num_beams, self.max_range, dtype=float)

        for i, angle in enumerate(world_angles):

            # rx, ry are coords of robot centre wrt world frame
            # xs, ys are coords of those points which lands on the obstacle wrt world frame
            xs = rx + steps * np.cos(angle) 
            ys = ry + steps * np.sin(angle)

            cols = np.floor(xs / env.resolution).astype(int) # find all the points along the beam (x-components)
            rows = np.floor(ys / env.resolution).astype(int) # find all the points along the beam (y-components)

            # out_of_bounds is basically for checking if the rays hits the boundary/walls
            out_of_bounds = (
                (rows < 0) | (rows >= env.rows) | (cols < 0) | (cols >= env.cols)
            )
            safe_rows = np.clip(rows, 0, env.rows - 1)
            safe_cols = np.clip(cols, 0, env.cols - 1)

            hits = out_of_bounds | (env.grid[safe_rows, safe_cols] == 1)

            # hit_indices stores only the index positions where a collision happened
            hit_indices = np.flatnonzero(hits)

            # If the beam hits an obstacle
            if hit_indices.size > 0:
                ideal_ranges[i] = steps[hit_indices[0]] # hit_indices[0] grabs the very first hit index where collsision happened.

        return world_angles, ideal_ranges

    # ------------------------------------------------------------------
    # STEP 3: Add Gaussian Measurement Noise
    # ------------------------------------------------------------------
    def add_gaussian_noise(
        self,
        ideal_ranges: np.ndarray,
        std_dev: float = 0.08,
        seed: int | None = 42,
    ) -> np.ndarray:

        rng = np.random.default_rng(seed) # random number generator
        noise = rng.normal(loc=0.01, scale=std_dev, size=ideal_ranges.shape) # gaussian noise

        noisy_ranges = ideal_ranges.copy()
        valid_hits = ideal_ranges < self.max_range
        noisy_ranges[valid_hits] = np.clip(
            ideal_ranges[valid_hits] + noise[valid_hits], # adding noise to only valid hits
            0.0,
            self.max_range, # restricts every result to stay between 0.0 and self.max_range
        )
        return noisy_ranges

    # ------------------------------------------------------------------
    # STEP 4A: Spatial Filtering (Single Scan) - 1D Bilateral Filter
    # ------------------------------------------------------------------
    def filter_bilateral(
        self,
        noisy_ranges: np.ndarray,
        window_radius: int = 2,
        sigma_idx: float = 1.5,
        sigma_range: float = 0.25,
    ) -> np.ndarray:
        """
        Smooth Gaussian range noise while preserving sharp corners and doorways.

        Args:
            noisy_ranges: Noisy 1D range array from add_gaussian_noise().
            window_radius: Number of neighbor beams to check on each side (2 -> 5-beam window).
            sigma_idx: Spatial smoothness in beam indices.
            sigma_range: Range jump threshold in meters (~3x noise std_dev).
        """
        n = len(noisy_ranges)
        filtered = noisy_ranges.copy()

        '''
        window_radius = 2, np.arange(-2, 3) produces [-2, -1, 0, 1, 2] - meaning 2 beams to the left, 
        the current beam itself (0), and 2 beams to the right '''
        offsets = np.arange(-window_radius, window_radius + 1) # offset is basically angular difference between the current beam and its neighbors

        ''' spatial_weights corresponds to angular weight: Closer neighbor beams get higher weight than 
        beams farther away. '''
        spatial_weights = np.exp(-0.5 * (offsets / sigma_idx) ** 2) 
        is_360 = np.isclose(self.fov_rad, 2 * np.pi)

        for i in range(n):
            # Leave open-space (max_range) beams untouched
            if noisy_ranges[i] >= self.max_range:
                continue

            # idxs is the indices of the neighbor beams (including the current beam itself)
            idxs = i + offsets
            if is_360:

                '''
                On a 360° LiDAR (n = 360), beam 0 deg and beam 359 deg are physically adjacent. 
                When i = 0, i + offsets gives [-2, -1, 0, 1, 2]. Taking % 360 wraps the negative indices 
                around to [358, 359, 0, 1, 2]'''
                idxs = idxs % n  # Wrap seamlessly across 0 / 360 degrees
                s_weights = spatial_weights
            else:
                in_bounds = (idxs >= 0) & (idxs < n)
                idxs = idxs[in_bounds]
                s_weights = spatial_weights[in_bounds]

            neighbor_ranges = noisy_ranges[idxs]

            # Ignore max_range neighbors so open space doesn't distort wall edges
            hit_mask = neighbor_ranges < self.max_range # marking only the neighbors that actually hit a real obstacle.
            neighbor_ranges = neighbor_ranges[hit_mask]
            s_weights = s_weights[hit_mask] # assigning spatial weights only to the neighbors that actually hit a real obstacle

            # Down-weight neighbors that sit across a large distance jump (edge/corner)
            range_diff = neighbor_ranges - noisy_ranges[i] # neighbor ranges - current beam range
 
            '''
            Range weight: Neighbors at a similar distance get high weight; if a neighbor jumps by a
            large distance (a corner or doorway), its weight drops close to 0, effectively ignoring it '''
            r_weights = np.exp(-0.5 * (range_diff / sigma_range) ** 2)

            weights = s_weights * r_weights
            filtered[i] = np.sum(weights * neighbor_ranges) / np.sum(weights)

        return filtered

    # ------------------------------------------------------------------
    # STEP 4B: Temporal Filtering (Multiple Scans) - 1D Kalman Filter
    # ------------------------------------------------------------------
    def filter_kalman_temporal(
        self,
        scan_history: list[np.ndarray],
        measurement_std: float = 0.08,
        process_var: float = 1e-4,
    ) -> np.ndarray:
        """
        Fuse multiple consecutive noisy scans from a stationary robot using a 1D Kalman Filter.
        """
        R = measurement_std ** 2  # Measurement noise variance
        Q = process_var           # Process noise variance (small if static)

        x_est = scan_history[0].copy()
        P = np.full_like(x_est, R)

        for z in scan_history[1:]:
            # Predict step
            P_pred = P + Q

            # Update step (only on valid obstacle hits)
            valid = z < self.max_range
            K = P_pred[valid] / (P_pred[valid] + R)  # Kalman gain
            x_est[valid] = x_est[valid] + K * (z[valid] - x_est[valid])
            P[valid] = (1.0 - K) * P_pred[valid]

        return x_est

    @staticmethod
    def polar_to_cartesian(
        robot_pose: tuple[float, float, float],
        world_angles: np.ndarray,
        ranges: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert (angle, range) measurements into 2D world hit coordinates (x, y)."""
        rx, ry, _ = robot_pose
        hx = rx + ranges * np.cos(world_angles)
        hy = ry + ranges * np.sin(world_angles)
        return hx, hy


def plot_scan(
    env: Environment2D,
    robot_pose: tuple[float, float, float],
    angles: np.ndarray,
    ideal_ranges: np.ndarray,
    noisy_ranges: np.ndarray | None = None,
    robot_radius: float = 0.3,
) -> None:
    """Visualize the ideal LiDAR scan and (optionally) compare it against the noisy scan."""
    rx, ry, theta = robot_pose
    ideal_x, ideal_y = Lidar2D.polar_to_cartesian(robot_pose, angles, ideal_ranges)

    n_panels = 2 if noisy_ranges is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6))
    axes = [axes] if n_panels == 1 else list(axes)

    def draw_base_map(ax, title: str) -> None:
        ax.imshow(
            env.grid,
            cmap="Greys",
            origin="lower",
            extent=[0, env.width, 0, env.height],
            interpolation="nearest",
        )
        ax.add_patch(Circle((rx, ry), robot_radius, color="tab:blue", zorder=4, label="AMR"))
        ax.arrow(
            rx,
            ry,
            robot_radius * 1.4 * np.cos(theta),
            robot_radius * 1.4 * np.sin(theta),
            head_width=0.15,
            color="navy",
            zorder=5,
        )
        ax.set_xlim(0, env.width)
        ax.set_ylim(0, env.height)
        ax.set_xlabel("X (meters)")
        ax.set_ylabel("Y (meters)")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", alpha=0.3)

    # Panel 1: Ideal LiDAR
    draw_base_map(axes[0], "Ideal LiDAR Scan")
    for hx, hy in zip(ideal_x, ideal_y):
        axes[0].plot([rx, hx], [ry, hy], color="deepskyblue", linewidth=0.6, alpha=0.45)
    axes[0].scatter(ideal_x, ideal_y, c="blue", s=18, zorder=5, label="Ideal Hits")
    axes[0].legend(loc="upper right")

    # Panel 2: Ideal vs. Gaussian Noisy LiDAR
    if noisy_ranges is not None:
        noisy_x, noisy_y = Lidar2D.polar_to_cartesian(robot_pose, angles, noisy_ranges)
        draw_base_map(axes[1], "LiDAR Scan with Gaussian Noise")
        for hx, hy in zip(noisy_x, noisy_y):
            axes[1].plot([rx, hx], [ry, hy], color="salmon", linewidth=0.6, alpha=0.4)
        axes[1].scatter(ideal_x, ideal_y, c="blue", s=14, alpha=0.45, zorder=4, label="Ideal Hits")
        axes[1].scatter(noisy_x, noisy_y, c="red", s=20, zorder=5, label="Noisy Hits")
        axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # ==========================================================
    # STEP 1: Build Environment & Place the AMR
    # ==========================================================
    env = Environment2D(width=12.0, height=10.0, resolution=0.01)
    env.add_boundary_walls(thickness=0.15)
    env.add_rectangle(3.0, 1.5, 0.4, 5.0)
    env.add_rectangle(7.5, 3.5, 0.4, 4.5)
    env.add_circle(5.5, 7.2, 0.7)
    env.add_circle(2.2, 7.5, 0.5)

    robot_pose = (5.2, 4.2, np.deg2rad(90))  # (x, y, heading_deg)
    lidar = Lidar2D(num_beams=72, max_range=6.0, fov_deg=360.0, step_size=0.025)

    # ==========================================================
    # STEP 2: Calculate Ideal LiDAR Distances
    # ==========================================================
    angles, ideal_ranges = lidar.scan_ideal(env, robot_pose)

    print("=== Step 2: Ideal LiDAR Sample (first 10 beams) ===")
    for i in range(10):
        deg = np.rad2deg(angles[i]) % 360
        print(f"Beam {i:02d} | Angle: {deg:6.1f} deg | Ideal Distance: {ideal_ranges[i]:.3f} m")

    # ==========================================================
    # STEP 3: Add Gaussian Noise (set False to test Step 2 alone)
    # ==========================================================
    RUN_STEP_3_NOISE = True

    if RUN_STEP_3_NOISE:
        noise_std = 0.08  # 8 cm standard deviation
        noisy_ranges = lidar.add_gaussian_noise(ideal_ranges, std_dev=noise_std, seed=42)

        print(f"\n=== Step 3: Ideal vs. Noisy (sigma = {noise_std} m, first 10 beams) ===")
        for i in range(10):
            err = noisy_ranges[i] - ideal_ranges[i]
            print(
                f"Beam {i:02d} | Ideal: {ideal_ranges[i]:.3f} m | "
                f"Noisy: {noisy_ranges[i]:.3f} m | Error: {err:+.3f} m"
            )

        plot_scan(env, robot_pose, angles, ideal_ranges, noisy_ranges)
    else:
        plot_scan(env, robot_pose, angles, ideal_ranges)


    # --- Option A: Single-scan Bilateral Filter ---
    filtered_ranges = lidar.filter_bilateral(
        noisy_ranges,
        window_radius=2,
        sigma_idx=1.5,
        sigma_range=0.25,  # ~3 * noise_std (0.08 m)
    )

    # --- Option B: Multi-scan Temporal Kalman Filter (e.g., 10 scans) ---
    scans = [lidar.add_gaussian_noise(ideal_ranges, std_dev=0.08, seed=s) for s in range(10)]
    kalman_ranges = lidar.filter_kalman_temporal(scans, measurement_std=0.08)

    # Compare errors on actual obstacle hits
    hits = ideal_ranges < lidar.max_range
    rmse_noisy = np.sqrt(np.mean((noisy_ranges[hits] - ideal_ranges[hits]) ** 2))
    rmse_bilateral = np.sqrt(np.mean((filtered_ranges[hits] - ideal_ranges[hits]) ** 2))
    rmse_kalman = np.sqrt(np.mean((kalman_ranges[hits] - ideal_ranges[hits]) ** 2))

    print(f"Noisy RMSE:     {rmse_noisy:.4f} m")
    print(f"Bilateral RMSE: {rmse_bilateral:.4f} m")
    print(f"Kalman RMSE:    {rmse_kalman:.4f} m")