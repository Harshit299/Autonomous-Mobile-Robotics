import re
import threading
import serial
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle


SERIAL_PORT = "COM6"   # ESP32 port
BAUD_RATE   = 921600   # must match MONITOR_BAUD in Lidar_Scan_Transmitter.ino
MAX_RANGE_M = 6.0      # radius in meters
REFRESH_MS  = 50       # plot refresh interval in ms (20 FPS)

POINT_RE = re.compile(r"angle=\s*([0-9.]+)\s*deg\s+dist=\s*([0-9.]+)\s*mm")

lock = threading.Lock()
stop_event = threading.Event()
shared_state = {
    "xy": np.empty((0, 2)),
    "count": 0,
    "rev": 0,
    "min_m": 0.0,
    "status": "Connecting...",
}


def open_esp32_serial(port: str, baud: int) -> serial.Serial:
    # Open serial port without holding ESP32 in reset via DTR/RTS
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.timeout = 0.2
    ser.dtr = False
    ser.rts = False
    ser.open()
    ser.reset_input_buffer()
    return ser


def serial_reader_worker():
    # Continuously read scans from ESP32 in background thread
    try:
        ser = open_esp32_serial(SERIAL_PORT, BAUD_RATE)
    except serial.SerialException as exc:
        with lock:
            shared_state["status"] = f"Serial error: {exc}"
        print(f"ERROR opening {SERIAL_PORT}: {exc}")
        return

    with lock:
        shared_state["status"] = "Waiting for LiDAR spin-up..."

    angles_deg = []
    dists_m = []
    rev_num = 0
    prev_angle = -1.0

    try:
        while not stop_event.is_set():
            raw = ser.readline()
            if not raw:
                continue

            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            match = POINT_RE.search(line)
            if match:
                ang = float(match.group(1))
                dist_m = float(match.group(2)) / 1000.0  # mm -> meters

                # Commit scan early if angle wraps around without a [Rev ...] header
                if prev_angle > 300.0 and ang < 60.0 and angles_deg:
                    publish_scan(angles_deg, dists_m, rev_num)
                    angles_deg.clear()
                    dists_m.clear()
                    rev_num += 1

                angles_deg.append(ang)
                dists_m.append(dist_m)
                prev_angle = ang

            elif line.startswith("[Rev "):
                rev_num += 1
                if angles_deg:
                    publish_scan(angles_deg, dists_m, rev_num)
                    angles_deg.clear()
                    dists_m.clear()
                    prev_angle = -1.0

            elif not line.startswith("min ") and not line.startswith("closest "):
                print("ESP32:", line)
    finally:
        ser.close()


def publish_scan(angles_deg: list[float], dists_m: list[float], rev_num: int):
    # Convert polar points to (x, y) and store for Matplotlib
    ang_rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
    r = np.asarray(dists_m, dtype=float)

    valid = (r > 0.0) & (r <= MAX_RANGE_M)
    if np.any(valid):
        x = r[valid] * np.cos(ang_rad[valid])
        y = r[valid] * np.sin(ang_rad[valid])
        xy = np.column_stack((x, y))
        min_m = float(np.min(r[valid]))
    else:
        xy = np.empty((0, 2))
        min_m = 0.0

    with lock:
        shared_state["xy"] = xy
        shared_state["count"] = len(xy)
        shared_state["rev"] = rev_num
        shared_state["min_m"] = min_m
        shared_state["status"] = "Live"


def main():
    reader = threading.Thread(target=serial_reader_worker, daemon=True)
    reader.start()

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_facecolor("#111418")
    fig.patch.set_facecolor("#111418")

    # Draw distance reference rings every 1m
    for radius in range(1, int(MAX_RANGE_M) + 1):
        ax.add_patch(
            Circle((0, 0), radius, fill=False, edgecolor="#2c3540", linestyle="--", linewidth=0.8)
        )
        ax.text(0.08, radius + 0.08, f"{radius} m", color="#7a8899", fontsize=8)

    # LiDAR origin marker
    ax.add_patch(Circle((0, 0), 0.15, color="#00b4d8", zorder=4, label="LiDAR"))
    scatter = ax.scatter([], [], c="#ff4949", s=20, zorder=5, label="Scan Points")

    ax.set_xlim(-MAX_RANGE_M, MAX_RANGE_M)
    ax.set_ylim(-MAX_RANGE_M, MAX_RANGE_M)
    ax.set_aspect("equal")
    ax.set_xlabel("X (meters)", color="white")
    ax.set_ylabel("Y (meters)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#3c4654")
    ax.legend(loc="upper right", facecolor="#1c222b", edgecolor="#3c4654", labelcolor="white")

    title = ax.set_title("RPLIDAR S3 Live Scan | Connecting...", color="white")

    def update(_frame):
        with lock:
            xy = shared_state["xy"]
            count = shared_state["count"]
            rev = shared_state["rev"]
            min_m = shared_state["min_m"]
            status = shared_state["status"]

        scatter.set_offsets(xy)
        if status == "Live":
            title.set_text(f"RPLIDAR S3 Live | Rev {rev} | Points: {count} | Closest: {min_m:.2f} m")
        else:
            title.set_text(f"RPLIDAR S3 Live | {status}")
        return scatter, title

    ani = FuncAnimation(fig, update, interval=REFRESH_MS, blit=False, cache_frame_data=False)

    try:
        plt.show()
    finally:
        stop_event.set()
        reader.join(timeout=1.0)


if __name__ == "__main__":
    main()