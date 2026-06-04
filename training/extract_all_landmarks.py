import cv2
import mediapipe as mp
import os
import csv

# Paths
DATASET_PATH = "Dataset"  # Your main dataset folder
CSV_FILE = "isl_all_data.csv"

# MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Prepare CSV header
header = []
for h in range(2):  # two hands
    for i in range(21):  # 21 landmarks
        header += [f"hand{h+1}_lm{i}_x", f"hand{h+1}_lm{i}_y", f"hand{h+1}_lm{i}_z"]
header.append("label")

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

# Loop through dataset folders
for gesture_type in os.listdir(DATASET_PATH):
    gesture_path = os.path.join(DATASET_PATH, gesture_type)
    if not os.path.isdir(gesture_path):
        continue

    for gesture_class in os.listdir(gesture_path):
        class_path = os.path.join(gesture_path, gesture_class)
        if not os.path.isdir(class_path):
            continue

        print(f"Processing {gesture_class}...")

        for file in os.listdir(class_path):
            file_path = os.path.join(class_path, file)
            # Check if video or image
            if file_path.endswith((".mp4", ".avi")):
                cap = cv2.VideoCapture(file_path)
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = hands.process(rgb)

                    row = []
                    if result.multi_hand_landmarks:
                        hand_count = len(result.multi_hand_landmarks)
                        # Hand 1
                        if hand_count >= 1:
                            for lm in result.multi_hand_landmarks[0].landmark:
                                row.extend([lm.x, lm.y, lm.z])
                        else:
                            row.extend([0]*63)
                        # Hand 2
                        if hand_count == 2:
                            for lm in result.multi_hand_landmarks[1].landmark:
                                row.extend([lm.x, lm.y, lm.z])
                        else:
                            row.extend([0]*63)
                        row.append(gesture_class)

                        with open(CSV_FILE, "a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(row)
                cap.release()
            elif file_path.endswith((".jpg", ".png")):
                frame = cv2.imread(file_path)
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                row = []
                if result.multi_hand_landmarks:
                    hand_count = len(result.multi_hand_landmarks)
                    if hand_count >= 1:
                        for lm in result.multi_hand_landmarks[0].landmark:
                            row.extend([lm.x, lm.y, lm.z])
                    else:
                        row.extend([0]*63)
                    if hand_count == 2:
                        for lm in result.multi_hand_landmarks[1].landmark:
                            row.extend([lm.x, lm.y, lm.z])
                    else:
                        row.extend([0]*63)
                    row.append(gesture_class)

                    with open(CSV_FILE, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(row)

print("All landmarks extracted and saved to", CSV_FILE)
