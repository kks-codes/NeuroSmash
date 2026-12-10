import os, sys
import cv2, mediapipe as mp, numpy as np, pandas as pd

clip = sys.argv[1]
vp = next((f"data/raw_videos/{clip}{e}" for e in (".mov", ".mp4")
           if os.path.exists(f"data/raw_videos/{clip}{e}")), None)
if vp is None:
    sys.exit("video not found")

hits = pd.read_csv(f"data/{clip}_pose_hits.csv")
hand = hits["hand"].iloc[0] if len(hits) else "right"
wrist_id = 16 if hand == "right" else 15
frames_f = hits["frame"].astype(int).tolist()
offs = [-3, 0, 3]
want = {}
for f in frames_f:
    for o in offs:
        want[f - 1 + o] = (f, o)

mp_pose, mp_draw = mp.solutions.pose, mp.solutions.drawing_utils
cap = cv2.VideoCapture(vp)
W, H = int(cap.get(3)), int(cap.get(4))
store, centers = {}, {}
with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose:
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if i in want:
            f, o = want[i]
            if res.pose_landmarks:
                mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                if o == 0:
                    w = res.pose_landmarks.landmark[wrist_id]
                    centers[f] = (int(w.x * W), int(w.y * H))
            store[(f, o)] = frame.copy()
        i += 1
cap.release()

box = 900
for f in frames_f:
    if f not in centers or any((f, o) not in store for o in offs):
        print("skipping frame", f, "(no pose or frame missing)")
        continue
    cx, cy = centers[f]
    x0 = int(max(0, min(W - box, cx - box // 2)))
    y0 = int(max(0, min(H - box, cy - box // 2 - 100)))
    tiles = []
    for o in offs:
        t = store[(f, o)][y0:y0 + box, x0:x0 + box]
        t = cv2.resize(t, (600, 600))
        cv2.putText(t, f"frame {f + o}", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(t)
    out = f"data/{clip}_hit_{f}.png"
    cv2.imwrite(out, np.hstack(tiles))
    print("saved", out)
