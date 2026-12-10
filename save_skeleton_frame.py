import sys
import cv2
import mediapipe as mp

clip = sys.argv[1]
frame_no = int(sys.argv[2])

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(f"data/raw_videos/{clip}.mov")
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no - 1)
ret, frame = cap.read()
cap.release()
if not ret:
    print("Could not read that frame")
    sys.exit()

with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
    results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

if results.pose_landmarks:
    mp_drawing.draw_landmarks(
        frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=6, circle_radius=8),
        mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=4),
    )
else:
    print("No pose found in that frame")

out = f"data/{clip}_skeleton_f{frame_no}.png"
cv2.imwrite(out, frame)
print("saved", out)