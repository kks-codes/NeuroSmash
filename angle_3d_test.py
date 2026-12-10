import pandas as pd
import numpy as np

df = pd.read_csv("data/smash1_landmarks.csv")

def angle3d(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def pt(row, i):
    return [row[f"lm{i}_x"], row[f"lm{i}_y"], row[f"lm{i}_z"]]

for _, row in df.head(7).iterrows():
    a = angle3d(pt(row, 12), pt(row, 14), pt(row, 16))
    print(int(row["frame"]), round(a, 1))