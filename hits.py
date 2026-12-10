import argparse
import numpy as np
import pandas as pd


def detect_hits(ball_csv, k=5, min_angle=60, min_gap=20, mid_y=None, min_move=30):
    
    df = pd.read_csv(ball_csv)
    ok = (df["Visibility"] == 1) & (df["Interpolated"] == 0)
    x = df["X"].where(ok).to_numpy(float)
    y = df["Y"].where(ok).to_numpy(float)
    frames = df["Frame"].to_numpy()

    cand = []
    for i in range(k, len(df) - k):
        pts = [x[i - k], y[i - k], x[i], y[i], x[i + k], y[i + k]]
        if np.isnan(pts).any():
            continue  # skip anything touching a gap
        v_in = np.array([x[i] - x[i - k], y[i] - y[i - k]])
        v_out = np.array([x[i + k] - x[i], y[i + k] - y[i]])
        if np.linalg.norm(v_in) < min_move or np.linalg.norm(v_out) < min_move:
            continue
        n = np.linalg.norm(v_in) * np.linalg.norm(v_out)
        ang = np.degrees(np.arccos(np.clip(v_in @ v_out / n, -1, 1)))
        if ang >= min_angle:
            cand.append((i, ang))

    # keep only the sharpest candidate within each min_gap window
    hits = []
    for i, ang in sorted(cand, key=lambda t: -t[1]):
        if all(abs(i - j) >= min_gap for j, _ in hits):
            hits.append((i, ang))
    hits.sort()

    out = []
    for i, ang in hits:
        side = None
        if mid_y is not None:
            side = "near" if y[i] > mid_y else "far"  # bigger y = lower in frame
        out.append((int(frames[i]), round(float(ang)), side))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ball_csv")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--min-angle", type=float, default=60)
    p.add_argument("--min-gap", type=int, default=20)
    p.add_argument("--mid-y", type=float, default=None)
    p.add_argument("--min-move", type=float, default=30)
    a = p.parse_args()
    for frame, ang, side in detect_hits(a.ball_csv, a.k, a.min_angle, a.min_gap, a.mid_y, a.min_move):
        print(f"frame {frame}  angle {ang}  side {side}")