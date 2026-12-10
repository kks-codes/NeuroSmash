import argparse
import pandas as pd
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("clip_name")
ap.add_argument("--hand", choices=["left", "right"], default="right",
                help="which hand holds the racket")
args = ap.parse_args()
clip_name = args.clip_name

df = pd.read_csv(f"data/{clip_name}_world.csv")

def calculate_angle(a, b, c):
    """Angle at point b, formed by points a-b-c (in degrees)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cosine_angle))

def get_point(row, lm_id):
    return [row[f"lm{lm_id}_x"], row[f"lm{lm_id}_y"], row[f"lm{lm_id}_z"]]

# MediaPipe landmark ids per side: shoulder, elbow, wrist, hip, knee, ankle
RIGHT = dict(sh=12, el=14, wr=16, hip=24, kn=26, an=28)
LEFT = dict(sh=11, el=13, wr=15, hip=23, kn=25, an=27)
H = RIGHT if args.hand == "right" else LEFT

def side_angles(row, S):
    return (
        calculate_angle(get_point(row, S["sh"]), get_point(row, S["el"]), get_point(row, S["wr"])),
        calculate_angle(get_point(row, S["el"]), get_point(row, S["sh"]), get_point(row, S["hip"])),
        calculate_angle(get_point(row, S["hip"]), get_point(row, S["kn"]), get_point(row, S["an"])),
    )

results = []
for _, row in df.iterrows():
    r_el, r_sh, r_kn = side_angles(row, RIGHT)
    l_el, l_sh, l_kn = side_angles(row, LEFT)
    h_el, h_sh, h_kn = (r_el, r_sh, r_kn) if args.hand == "right" else (l_el, l_sh, l_kn)

    results.append({
        "frame": row["frame"],
        # original columns, unchanged so older scripts still work
        "right_elbow_angle": r_el,
        "left_elbow_angle": l_el,
        "right_shoulder_angle": r_sh,
        "right_knee_angle": r_kn,
        # new: hitting side, picked by --hand
        "hit_elbow_angle": h_el,
        "hit_shoulder_angle": h_sh,
        "hit_knee_angle": h_kn,
    })

angles_df = pd.DataFrame(results)
angles_df.to_csv(f"data/{clip_name}_angles.csv", index=False)

print(f"Computed angles for {len(angles_df)} frames (hitting hand: {args.hand})")
print(angles_df.head())
