import cv2
import pandas as pd

clip = "smash1"
frame_no = 3

df = pd.read_csv(f"data/{clip}_landmarks.csv")
row = df[df["frame"] == frame_no].iloc[0]

cap = cv2.VideoCapture(f"data/raw_videos/{clip}.mov")
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no - 1)
ret, frame = cap.read()
h, w, _ = frame.shape

for lm_id, name in [(12, "shoulder"), (14, "elbow"), (16, "wrist")]:
    x = int(row[f"lm{lm_id}_x"] * w)
    y = int(row[f"lm{lm_id}_y"] * h)
    cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)
    cv2.putText(frame, name, (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

cv2.imwrite("data/frame_check.png", frame)
print("saved data/frame_check.png")