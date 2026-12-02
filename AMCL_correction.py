''' THIS CODE SIMULATES THE EFFECT OF AMCL CORRECTIONS ON TWO ROBOTS: 
ONE WITH ODOMETRY AND ONE WITHOUT. IT VISUALIZES HOW THE VELOCITY COMMANDS 
AND PHYSICAL POSITIONS DIFFER BETWEEN THE TWO SCENARIOS '''

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Simulation Parameters ---
dt = 0.05              # Control loop at 20 Hz
t_max = 6.0            # Simulate for 6 seconds
time_steps = int(t_max / dt)
t_data = np.linspace(0, t_max, time_steps)

v_target = 0.5         # Target speed: 0.5 m/s
Kp = 0.8               # Controller Proportional Gain

# --- Data Arrays ---
vel_cmd_A = np.zeros(time_steps)
vel_cmd_B = np.zeros(time_steps)
vel_cmd_A[0] = v_target
vel_cmd_B[0] = v_target

# True physical positions (for the animation visual)
pos_true_A = np.zeros(time_steps)
pos_true_B = np.zeros(time_steps)

# Internal State Variables
x_est_map_A = 0.0      # Robot A's position tracked directly in map frame
x_odom_B = 0.0         # Robot B's position tracked in local odom frame
map_to_odom_B = 0.0    # Robot B's AMCL correction offset

amcl_trigger_times = []

# --- Control Loop Simulation ---
for i in range(1, time_steps):
    # Store previous estimates to calculate apparent velocity
    x_est_map_A_prev = x_est_map_A
    x_odom_B_prev = x_odom_B
    
    # 1. Dead Reckoning (Robot moves forward based on last velocity command)
    x_est_map_A += vel_cmd_A[i-1] * dt
    x_odom_B += vel_cmd_B[i-1] * dt
    
    pos_true_A[i] = pos_true_A[i-1] + vel_cmd_A[i-1] * dt
    pos_true_B[i] = pos_true_B[i-1] + vel_cmd_B[i-1] * dt
    
    # 2. AMCL Global Correction (The "Teleport")
    # Simulate a LiDAR correction every 2 seconds finding a 15 cm drift error
    if i % int(2.0 / dt) == 0:
        amcl_trigger_times.append(t_data[i])
        
        # SCENARIO A: No Odom. Map position takes the jump directly.
        x_est_map_A -= 0.15 
        
        # SCENARIO B: With Odom. TF tree absorbs the jump. Odom is untouched.
        map_to_odom_B -= 0.15 
        
    # 3. Motor Controller Calculations
    # The controller calculates velocity based on the change in its local tracking frame.
    
    # Controller A (Looks at Map Frame)
    v_apparent_A = (x_est_map_A - x_est_map_A_prev) / dt
    vel_cmd_A[i] = vel_cmd_A[i-1] + Kp * (v_target - v_apparent_A) 
    
    # Controller B (Looks at Odom Frame)
    v_apparent_B = (x_odom_B - x_odom_B_prev) / dt
    vel_cmd_B[i] = vel_cmd_B[i-1] + Kp * (v_target - v_apparent_B)

# --- Matplotlib Setup and Animation ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
fig.canvas.manager.set_window_title("ROS 2 Odom vs No-Odom Simulation")

# Top Subplot: Velocity Graph
ax1.set_title("Motor Velocity Commands (/cmd_vel)")
ax1.set_xlim(0, t_max)
ax1.set_ylim(-1.0, 4.0)
ax1.set_ylabel("Velocity (m/s)")
ax1.grid(True)
ax1.axhline(v_target, color='gray', linestyle='--', label="Target Velocity (0.5 m/s)")

line_vel_A, = ax1.plot([], [], 'r-', lw=2, label="Scenario A (No Odom)")
line_vel_B, = ax1.plot([], [], 'b-', lw=2, label="Scenario B (With Odom)")
ax1.legend(loc="upper right")

# Draw vertical lines where AMCL corrections happen
for t_amcl in amcl_trigger_times:
    ax1.axvline(x=t_amcl, color='orange', linestyle=':', alpha=0.7)
    ax1.text(t_amcl + 0.05, 3.5, "AMCL Correction", color='orange', fontsize=9)

# Bottom Subplot: Physical Position
ax2.set_title("Physical Robot Position")
ax2.set_xlim(0, 3.5)
ax2.set_ylim(0, 3)
ax2.set_xlabel("Distance (m)")
ax2.set_yticks([1, 2])
ax2.set_yticklabels(["Scenario B (Smooth)", "Scenario A (Jerky)"])
ax2.grid(True)

point_A, = ax2.plot([], [], 'ro', markersize=15)
point_B, = ax2.plot([], [], 'bo', markersize=15)

# Animation Update Function
def update(frame):
    # Update velocity graph
    line_vel_A.set_data(t_data[:frame], vel_cmd_A[:frame])
    line_vel_B.set_data(t_data[:frame], vel_cmd_B[:frame])
    
    # Update physical positions
    point_A.set_data([pos_true_A[frame]], [2])
    point_B.set_data([pos_true_B[frame]], [1])
    
    return line_vel_A, line_vel_B, point_A, point_B

ani = animation.FuncAnimation(fig, update, frames=time_steps, interval=dt*1000, blit=True, repeat=True)

plt.tight_layout()
plt.show()