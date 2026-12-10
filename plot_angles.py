import pandas as pd
import matplotlib.pyplot as plt

net = pd.read_csv("data/clip1_angles.csv")
smash = pd.read_csv("data/smash1_angles.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
cols = ["right_elbow_angle", "right_shoulder_angle", "right_knee_angle"]
titles = ["Right elbow", "Right shoulder", "Right knee"]

for ax, col, title in zip(axes, cols, titles):
    ax.plot(net["frame"], net[col], label="Net shot")
    ax.plot(smash["frame"], smash[col], label="Smash")
    ax.set_title(title + " angle")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Degrees")
    ax.legend()

plt.tight_layout()
plt.savefig("data/angle_comparison.png", dpi=150)
print("saved data/angle_comparison.png")