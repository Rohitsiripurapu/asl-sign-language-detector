"""
collect_data.py
Step 1: Collect hand landmark data for each ASL letter.

HOW TO USE:
  python collect_data.py

- Press the letter key (A-Z) to start recording that letter
- Hold your hand sign steady — it captures 100 samples automatically
- Press Q to quit when done
- Data saved to: dataset/landmarks.pkl
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import time

# ── Config ────────────────────────────────────────────────────────────────────
SAMPLES_PER_CLASS = 150       # samples to collect per letter
DATASET_DIR = "dataset"
DATASET_FILE = os.path.join(DATASET_DIR, "landmarks.pkl")
LETTERS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]

# MediaPipe — use GPU delegate if available
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

os.makedirs(DATASET_DIR, exist_ok=True)

# Load existing data if any
if os.path.exists(DATASET_FILE):
    with open(DATASET_FILE, 'rb') as f:
        data = pickle.load(f)
    print(f"[INFO] Loaded existing dataset: {sum(len(v) for v in data.values())} samples")
else:
    data = {letter: [] for letter in LETTERS}
    print("[INFO] Starting fresh dataset")


def extract_landmarks(hand_landmarks):
    """
    Extract normalized 63-feature vector from MediaPipe hand landmarks.
    Normalized relative to wrist position for translation invariance.
    """
    landmarks = []
    wrist = hand_landmarks.landmark[0]
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    # L2 normalize for scale invariance
    arr = np.array(landmarks, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr


def draw_ui(frame, current_letter, count, total, collecting, fps):
    h, w = frame.shape[:2]

    # Dark overlay top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (13, 17, 23), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Title
    cv2.putText(frame, "ASL Data Collector", (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 90, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 100), 1, cv2.LINE_AA)

    # Current letter + count
    if current_letter:
        color = (100, 255, 100) if collecting else (255, 200, 0)
        cv2.putText(frame, f"Letter: {current_letter}", (12, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{count}/{total}", (w - 90, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # Progress bar
        bar_w = int((count / total) * (w - 24))
        cv2.rectangle(frame, (12, 54), (w - 12, 58), (40, 40, 40), -1)
        cv2.rectangle(frame, (12, 54), (12 + bar_w, 58), (100, 200, 100), -1)

    # Bottom instructions
    cv2.rectangle(frame, (0, h - 36), (w, h), (13, 17, 23), -1)
    cv2.putText(frame, "Press A-Z to collect | Q to quit | SPACE to pause",
                (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)

    # Show collected counts for each letter
    collected_str = " ".join(
        f"{l}:{len(data[l])}" for l in LETTERS if len(data[l]) > 0
    )
    if collected_str:
        cv2.putText(frame, collected_str[:80], (12, h - 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 160, 80), 1, cv2.LINE_AA)

    return frame


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # reduce latency

    current_letter = None
    collecting = False
    paused = False
    prev_time = time.time()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
        model_complexity=1       # 0=fast, 1=balanced, use 0 if slow
    ) as hands:

        print("[INFO] Camera ready. Press A-Z to start collecting.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # FPS calc
            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            hand_detected = False

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    hand_detected = True

                    # Draw skeleton
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )

                    # Collect sample ONLY when hand is actually detected
                    if collecting and current_letter and not paused and hand_detected:
                        features = extract_landmarks(hand_landmarks)
                        data[current_letter].append(features)

                        if len(data[current_letter]) >= SAMPLES_PER_CLASS:
                            collecting = False
                            print(f"[DONE] {current_letter}: {len(data[current_letter])} samples collected")
                            # Auto-save
                            with open(DATASET_FILE, 'wb') as f:
                                pickle.dump(data, f)
                            print(f"[SAVED] Dataset saved to {DATASET_FILE}")

            # No hand warning
            if collecting and not hand_detected:
                cv2.putText(frame, "NO HAND DETECTED", (120, 350),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2, cv2.LINE_AA)

            count = len(data[current_letter]) if current_letter else 0
            frame = draw_ui(frame, current_letter, count, SAMPLES_PER_CLASS, collecting, fps)

            cv2.imshow("ASL Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC to quit (not Q — Q is a letter!)
                break
            elif key == ord(' '):
                paused = not paused
            elif 65 <= key <= 90 or 97 <= key <= 122:
                letter = chr(key).upper()
                current_letter = letter
                collecting = True
                if letter not in data:
                    data[letter] = []
                print(f"[COLLECTING] Letter: {letter} (have {len(data[letter])} samples)")

    cap.release()
    cv2.destroyAllWindows()

    # Final save
    total = sum(len(v) for v in data.values())
    print(f"\n[FINAL] Total samples: {total}")
    with open(DATASET_FILE, 'wb') as f:
        pickle.dump(data, f)
    print(f"[SAVED] {DATASET_FILE}")


if __name__ == "__main__":
    main()
