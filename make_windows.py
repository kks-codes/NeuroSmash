import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("clip")
ap.add_argument("--half", type=int, default=2, help="frames each side of the hit (2 = 5-frame window)")
ap.add_argument("--reliable-only", action="store_true", help="skip hits where arm_reliable is False")
ap.add_argument("--exclude", type=int, nargs="*", default=[], help="hit frames to drop")
a = ap.parse_args()

hits = pd.read_csv(f"data/{a.clip}_pose_hits.csv")
ang = pd.read_csv(f"data/{a.clip}_angles.csv")
ang["frame"] = ang["frame"].astype(int)

if a.reliable_only:
    hits = hits[hits["arm_reliable"]]
hits = hits[~hits["frame"].isin(a.exclude)]
rows = []
for f in hits["frame"].astype(int):
    w = ang[(ang["frame"] >= f - a.half) & (ang["frame"] <= f + a.half)]
    if w.empty:
        continue
    sh = w["hit_shoulder_angle"]
    rows.append({
        "hit_frame": f,
        "elbow_mean": round(w["hit_elbow_angle"].mean(), 1),
        "elbow_min": round(w["hit_elbow_angle"].min(), 1),
        "elbow_max": round(w["hit_elbow_angle"].max(), 1),
        "shoulder_peak": round(sh.max(), 1),
        "shoulder_peak_frame": int(w.loc[sh.idxmax(), "frame"]),
        "knee_mean": round(w["hit_knee_angle"].mean(), 1),
    })

out = pd.DataFrame(rows)
out.to_csv(f"data/{a.clip}_hit_windows.csv", index=False)
print(out.to_string(index=False))
print(f"\n{len(out)} hits saved to data/{a.clip}_hit_windows.csv")