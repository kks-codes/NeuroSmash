import cv2, pandas as pd

video = "/Users/karenshreya/Downloads/neurosmash/data/raw_videos/rally9_crop.mp4"
csv = "prediction/rally9_crop_ball_clean.csv"
out = "prediction/rally9_overlay_clean.mp4"

df = pd.read_csv(csv).set_index("Frame")
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.putText(frame, str(i), (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    if i in df.index and df.loc[i, "Visibility"] == 1:
        x, y = int(df.loc[i, "X"]), int(df.loc[i, "Y"])
        color = (0, 255, 255) if df.loc[i, "Interpolated"] == 1 else (0, 0, 255)
        cv2.circle(frame, (x, y), 25, color, 4)
    w.write(frame)
    i += 1

cap.release()
w.release()
print("done", i, "frames")
