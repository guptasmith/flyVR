import numpy as np
import matplotlib.pyplot as plt

# Load data
data = np.genfromtxt("/mnt/g/Other computers/neuralsys/smith/flyVR/matrixStatic/behavioral_data/fly364/trial1.csv", delimiter=",", skip_header=1)
x = data[:, 4].astype(float)
y = data[:, 3].astype(float)

CENTER = np.array([500.0, 500.0])
RESET_JUMP = 80.0

# --- Detect resets ---
dx = np.diff(x)
dy = np.diff(y)
jump_idx = np.where((np.abs(dx) > RESET_JUMP) | (np.abs(dy) > RESET_JUMP))[0]

# Split into runs
split_idx = np.concatenate(([0], jump_idx + 1, [len(x)]))
runs = [(split_idx[i], split_idx[i+1]) for i in range(len(split_idx)-1)]

# --- Stitch trajectory ---
pos_stitched = np.array([0.0, 0.0])
stitched = []

for s, e in runs:
    if e - s < 2:
        continue

    pts = np.column_stack([x[s:e], y[s:e]])

    for i in range(1, len(pts)):
        prev = pts[i - 1]
        curr = pts[i]
        delta = curr - prev

        # Radial unit (towards center)
        r_vec = CENTER - curr
        r_norm = np.linalg.norm(r_vec)
        if r_norm < 1e-6:
            continue
        r_hat = r_vec / r_norm

        # --- IMPORTANT PART ---
        # Clockwise tangent (perpendicular axis)
        # This maps clockwise/right arena motion  +x
        t_hat = np.array([r_hat[1], -r_hat[0]])

        # Project displacement
        dy_local = np.dot(delta, r_hat)   # radial (up)
        dx_local = np.dot(delta, t_hat)  # perpendicular (right)

        # Accumulate stitched position
        pos_stitched = pos_stitched + np.array([dx_local, dy_local])
        stitched.append(pos_stitched.copy())

stitched = np.vstack(stitched)

# --- Measure net drift ---
net_dx = stitched[-1, 0] - stitched[0, 0]
print("Net stitched x drift:", net_dx)

# --- Plot ---
plt.figure(figsize=(4, 8))
plt.plot(stitched[:, 0], stitched[:, 1], linewidth=2)
plt.scatter([0], [0], color='green', s=40, label="start")
plt.gca().set_aspect('equal', adjustable='box')
plt.axis('off')
plt.title("Stitched trajectory (CW tangent)")
plt.legend()

plt.savefig("stitched_local_axes_cw.png", dpi=300, bbox_inches='tight')
plt.show()
