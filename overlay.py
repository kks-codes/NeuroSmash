import sys, cv2, pandas as pd

video, csv_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
df = pd.read_csv(csv_path).sort_values("Frame")

cap = cv2.VideoCapture(video)
W, H, fps, n = int(cap.get(3)), int(cap.get(4)), cap.get(5), int(cap.get(7))
print("video:", W, "x", H, "| fps", round(fps, 2), "| frames", n, "| csv rows", len(df))
print("visibility counts:", df["Visibility"].value_counts().to_dict())

v = df[df["Visibility"] == 1]
if len(v):
    print("X range", v["X"].min(), v["X"].max(), "| Y range", v["Y"].min(), v["Y"].max())
cons = df["Visibility"].eq(1) & df["Visibility"].shift().eq(1)
big = (df["X"].diff().abs() > 150) | (df["Y"].diff().abs() > 150)
print("jumps over 150px between consecutive detections:", int((cons & big).sum()))

d = df.set_index("Frame")
r = max(15, W // 80)
w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.putText(frame, str(i), (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    if i in d.index and d.loc[i, "Visibility"] == 1:
        cv2.circle(frame, (int(d.loc[i, "X"]), int(d.loc[i, "Y"])), r, (0, 0, 255), 4)
    w.write(frame)
    i += 1
cap.release()
w.release()
print("saved", out)
