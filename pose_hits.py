import argparse, os, sys
import numpy as np
import pandas as pd
import cv2

ap = argparse.ArgumentParser(description="Find contact candidates from wrist speed (no ball needed)")
ap.add_argument("clip")
ap.add_argument("--smooth", type=int, default=3, help="smoothing window in frames")
ap.add_argument("--min-gap-s", type=float, default=1.0, help="min seconds between hits")
ap.add_argument("--frac", type=float, default=0.5, help="peak must be this fraction of the fastest peak")
a = ap.parse_args()

vp = None
for ext in (".mov", ".mp4"):
    p = f"data/raw_videos/{a.clip}{ext}"
    if os.path.exists(p):
        vp = p
        break
if vp is None:
    sys.exit("video not found in data/raw_videos")
cap = cv2.VideoCapture(vp)
W, H, fps = cap.get(3), cap.get(4), cap.get(5)
cap.release()
fps = fps if fps > 0 else 30.0

lm = pd.read_csv(f"data/{a.clip}_landmarks.csv")
ang = pd.read_csv(f"data/{a.clip}_angles.csv")
lm["frame"] = lm["frame"].astype(int)
ang["frame"] = ang["frame"].astype(int)

full = pd.DataFrame({"frame": np.arange(lm["frame"].min(), lm["frame"].max() + 1)})
lm = full.merge(lm, on="frame", how="left")
print("frames:", len(full), "| with landmarks:", int(lm["lm0_x"].notna().sum()), "| fps:", round(fps, 2))

def px(i):
    return lm[f"lm{i}_x"] * W, lm[f"lm{i}_y"] * H

# body length (shoulder to hip, pixels) so speed doesn't depend on zoom
sx, sy = px(12)
hx, hy = px(24)
torso = np.hypot(sx - hx, sy - hy).median()

speeds = {}
for name, idx in (("right", 16), ("left", 15)):
    x, y = px(idx)
    sp = np.hypot(x.diff(), y.diff()) / torso * fps  # body lengths per second
    bad = (lm[f"lm{idx}_vis"] < 0.5) | (lm[f"lm{idx}_vis"].shift() < 0.5)
    sp[bad] = np.nan
    speeds[name] = sp.rolling(a.smooth, center=True, min_periods=1).mean()

hand = max(speeds, key=lambda k: speeds[k].quantile(0.95))
s = speeds[hand].fillna(0).to_numpy()
print("racket hand (faster wrist):", hand)

thr = a.frac * s.max()
min_gap = int(a.min_gap_s * fps)
cands = [i for i in range(1, len(s) - 1) if s[i] >= thr and s[i] >= s[i - 1] and s[i] >= s[i + 1]]
cands.sort(key=lambda i: -s[i])
peaks = []
for i in cands:
    if all(abs(i - j) >= min_gap for j in peaks):
        peaks.append(i)
peaks.sort()

arm = (12, 14, 16) if hand == "right" else (11, 13, 15)
elbow_col = f"{hand}_elbow_angle"
rows = []
for i in peaks:
    f = int(full.loc[i, "frame"])
    r = ang[ang["frame"] == f]
    row = {
        "frame": f,
        "time_s": round((f - 1) / fps, 2),
        "hand": hand,
        "wrist_speed": round(float(s[i]), 1),
        "elbow": round(float(r[elbow_col].iloc[0]), 1) if len(r) else np.nan,
        "right_shoulder": round(float(r["right_shoulder_angle"].iloc[0]), 1) if len(r) else np.nan,
        "right_knee": round(float(r["right_knee_angle"].iloc[0]), 1) if len(r) else np.nan,
        "arm_reliable": bool(min(lm.loc[i, f"lm{k}_vis"] for k in arm) > 0.5),
    }
    rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(f"data/{a.clip}_pose_hits.csv", index=False)
print()
print(out.to_string(index=False))
print("\nsaved", f"data/{a.clip}_pose_hits.csv")
