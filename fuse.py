import argparse, os, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description="Fuse pose and ball data for one near-player clip")
ap.add_argument("clip", help="pose clip name, e.g. rally9_near")
ap.add_argument("--ball", required=True, help="clean ball csv")
ap.add_argument("--start", type=int, required=True,
                help="ball-video frame where the near clip's first frame sits")
ap.add_argument("--box", type=float, nargs=4, required=True, metavar=("X", "Y", "W", "H"),
                help="crop box of the near clip, in ball-video pixels")
ap.add_argument("--fps", type=float, default=59.94)
ap.add_argument("--hits", nargs="*", default=[],
                help="confirmed hits as frame:hitter, e.g. 141:near 176:far")
ap.add_argument("--auto-hits", action="store_true",
                help="detect hits from the ball track instead of typing --hits")
ap.add_argument("--mid-y", type=float, default=None,
                help="ball-video y splitting far (above) from near (below); default = top of crop box")
ap.add_argument("--min-move", type=float, default=30)
ap.add_argument("--first-hitter", choices=["near", "far"], default=None,
                help="who hit first in the window; hitters then alternate")
a = ap.parse_args()

ball_path = os.path.expanduser(a.ball)
if not os.path.exists(ball_path):
    sys.exit(f"ball csv not found: {ball_path}")

ang = pd.read_csv(f"data/{a.clip}_angles.csv")
lm = pd.read_csv(f"data/{a.clip}_landmarks.csv")
ball = pd.read_csv(ball_path)
if "Interpolated" not in ball.columns:
    ball["Interpolated"] = 0
for d in (ang, lm):
    d["frame"] = d["frame"].astype(int)

bx0, by0, bw, bh = a.box
vis = ["lm11_vis", "lm12_vis", "lm13_vis", "lm14_vis", "lm15_vis", "lm16_vis"]
df = ang.merge(lm[["frame", "lm16_x", "lm16_y"] + vis], on="frame")

# pose frames count from 1, so pose frame f sits at ball-video frame start + f - 1
df["crop_frame"] = df["frame"] + a.start - 1
df["time_s"] = (df["crop_frame"] / a.fps).round(3)
df["right_arm_ok"] = df[["lm12_vis", "lm14_vis", "lm16_vis"]].min(axis=1) > 0.5
df["left_arm_ok"] = df[["lm11_vis", "lm13_vis", "lm15_vis"]].min(axis=1) > 0.5
df["wrist_x"] = bx0 + df["lm16_x"] * bw
df["wrist_y"] = by0 + df["lm16_y"] * bh

b = ball.rename(columns={"Frame": "crop_frame", "X": "ball_x", "Y": "ball_y"})
df = df.merge(b[["crop_frame", "ball_x", "ball_y", "Visibility", "Interpolated"]],
              on="crop_frame", how="left")
df["ball_real"] = (df["Visibility"] == 1) & (df["Interpolated"] == 0)
df["wrist_ball_dist"] = np.hypot(df["wrist_x"] - df["ball_x"], df["wrist_y"] - df["ball_y"])
df.loc[~df["ball_real"], "wrist_ball_dist"] = np.nan

keep = ["frame", "crop_frame", "time_s", "right_elbow_angle", "left_elbow_angle",
        "right_shoulder_angle", "right_knee_angle", "right_arm_ok", "left_arm_ok",
        "ball_x", "ball_y", "ball_real", "wrist_ball_dist"]
df[keep].to_csv(f"data/{a.clip}_fusion.csv", index=False)

print("frames:", len(df))
print("right arm reliable:", int(df["right_arm_ok"].sum()),
      "| left arm reliable:", int(df["left_arm_ok"].sum()))
print("real ball detections:", int(df["ball_real"].sum()))

bxs, bys = df["ball_x"].to_numpy(), df["ball_y"].to_numpy()
real = df["ball_real"].to_numpy()
turns = []
for i in range(1, len(df) - 1):
    if real[i - 1] and real[i] and real[i + 1]:
        v1 = np.array([bxs[i] - bxs[i - 1], bys[i] - bys[i - 1]])
        v2 = np.array([bxs[i + 1] - bxs[i], bys[i + 1] - bys[i]])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 5 and n2 > 5:
            ang_deg = np.degrees(np.arccos(np.clip(v1 @ v2 / (n1 * n2), -1, 1)))
            if ang_deg > 60:
                turns.append((int(df.loc[i, "frame"]), int(df.loc[i, "crop_frame"]), round(float(ang_deg))))
print("sharp ball direction changes (pose frame, ball-video frame, degrees):", turns)

rows = []
hits_list = list(a.hits)
if a.auto_hits:
    from hits import detect_hits
    mid_y = a.mid_y if a.mid_y is not None else by0
    lo, hi = int(df["crop_frame"].min()), int(df["crop_frame"].max())
    auto = detect_hits(ball_path, min_move=a.min_move, mid_y=mid_y)
    auto = [(f, deg, side) for f, deg, side in auto if lo <= f <= hi]
    if a.first_hitter:
        order = ["near", "far"] if a.first_hitter == "near" else ["far", "near"]
        auto = [(f, deg, order[i % 2]) for i, (f, deg, side) in enumerate(auto)]
    print("auto hits (ball-video frame, degrees, side):", auto)
    hits_list = [f"{f}:{side}" for f, deg, side in auto]
for h in hits_list:
    f, who = h.split(":")
    f = int(f)
    row = {"crop_frame": f, "time_s": round(f / a.fps, 2), "hitter": who}
    r = df[df["crop_frame"] == f]
    if who == "near" and len(r):
        r = r.iloc[0]
        row["right_elbow"] = round(r["right_elbow_angle"], 1)
        row["right_shoulder"] = round(r["right_shoulder_angle"], 1)
        row["right_knee"] = round(r["right_knee_angle"], 1)
        row["right_arm_reliable"] = bool(r["right_arm_ok"])
    rows.append(row)
if rows:
    c = pd.DataFrame(rows)
    c.to_csv(f"data/{a.clip}_contacts.csv", index=False)
    print()
    print(c.to_string(index=False))
print("\nsaved", f"data/{a.clip}_fusion.csv")
