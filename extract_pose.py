import os
import sys
import cv2
import mediapipe as mp
import csv

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

clip_name = sys.argv[1]
video_path = f"data/raw_videos/{clip_name}.mov"
if not os.path.exists(video_path):
    video_path = f"data/raw_videos/{clip_name}.mp4"
output_csv = f"data/{clip_name}_landmarks.csv"
world_csv = f"data/{clip_name}_world.csv"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Failed to open video")
    exit()

header = ["frame"]
for i in range(33):
    header += [f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_vis"]

with open(output_csv, "w", newline="") as f, open(world_csv, "w", newline="") as fw:
    writer = csv.writer(f)
    world_writer = csv.writer(fw)
    writer.writerow(header)
    world_writer.writerow(header)

    with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose:
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks and results.pose_world_landmarks:
                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                row = [frame_count]
                for lm in results.pose_landmarks.landmark:
                    row += [lm.x, lm.y, lm.z, lm.visibility]
                writer.writerow(row)

                wrow = [frame_count]
                for lm in results.pose_world_landmarks.landmark:
                    wrow += [lm.x, lm.y, lm.z, lm.visibility]
                world_writer.writerow(wrow)

            cv2.imshow("frame", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

print(f"Total frames read: {frame_count}")
cap.release()
cv2.destroyAllWindows()
print(f"Saved {output_csv} and {world_csv}")