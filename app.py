"""
app.py
Step 3: Run the live ASL detector.

HOW TO USE:
  python app.py

Controls:
  SPACE  - clear word builder
  ENTER  - speak the word (if pyttsx3 installed)
  S      - screenshot
  Q/ESC  - quit
"""

import cv2
import mediapipe as mp
import numpy as np
import torch
import time
import os
import collections
from model import ASLClassifier, get_device, load_model

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH      = "models/asl_model.pth"
LETTERS         = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
WINDOW_NAME     = "ASL Sign Language Detector"
CAM_WIDTH       = 1280
CAM_HEIGHT      = 720
TARGET_FPS      = 60
CONFIDENCE_THRESH = 0.65    # min confidence to count a detection
HOLD_FRAMES     = 20        # frames to hold same letter before adding to word
SMOOTHING_WINDOW = 8        # prediction smoothing window

# Colors (BGR)
C_BG        = (13,  17,  23)
C_PANEL     = (22,  27,  34)
C_ACCENT    = (124, 58,  237)    # purple
C_ACCENT2   = (16,  185, 129)    # green
C_TEXT      = (226, 232, 240)
C_MUTED     = (100, 116, 139)
C_WARNING   = (239, 68,  68)
C_WHITE     = (255, 255, 255)
C_BORDER    = (48,  54,  61)

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_hands        = mp.solutions.hands
mp_drawing      = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

HAND_LANDMARK_STYLE = mp_drawing.DrawingSpec(color=(124, 58, 237), thickness=2, circle_radius=3)
HAND_CONNECTION_STYLE = mp_drawing.DrawingSpec(color=(16, 185, 129), thickness=2)


def extract_landmarks(hand_landmarks):
    """63-feature normalized vector. Translation + scale invariant."""
    landmarks = []
    wrist = hand_landmarks.landmark[0]
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    arr = np.array(landmarks, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr


class PredictionSmoother:
    """
    Rolling majority vote over last N frames.
    Eliminates flickering predictions.
    """
    def __init__(self, window=SMOOTHING_WINDOW):
        self.window = window
        self.buffer = collections.deque(maxlen=window)

    def update(self, letter, confidence):
        self.buffer.append((letter, confidence))

    def get_stable(self):
        if not self.buffer:
            return None, 0.0
        letters = [x[0] for x in self.buffer]
        most_common = max(set(letters), key=letters.count)
        count = letters.count(most_common)
        avg_conf = np.mean([x[1] for x in self.buffer if x[0] == most_common])
        stability = count / len(self.buffer)
        return most_common, float(avg_conf * stability)

    def clear(self):
        self.buffer.clear()


class WordBuilder:
    """
    Adds a letter to the word only after it's held for HOLD_FRAMES.
    Prevents accidental fast additions.
    """
    def __init__(self):
        self.word       = []
        self.last_letter = None
        self.hold_count  = 0
        self.hold_thresh = HOLD_FRAMES

    def update(self, letter, confidence):
        if confidence < CONFIDENCE_THRESH:
            self.last_letter = None
            self.hold_count  = 0
            return False

        if letter == self.last_letter:
            self.hold_count += 1
            if self.hold_count == self.hold_thresh:
                self.word.append(letter)
                self.hold_count = 0
                return True  # letter added
        else:
            self.last_letter = letter
            self.hold_count  = 1
        return False

    def backspace(self):
        if self.word:
            self.word.pop()

    def clear(self):
        self.word = []
        self.last_letter = None
        self.hold_count  = 0

    def get_word(self):
        return "".join(self.word)

    def get_progress(self):
        """0.0 to 1.0 progress toward adding next letter."""
        if self.hold_count == 0:
            return 0.0
        return min(self.hold_count / self.hold_thresh, 1.0)


# ── Drawing helpers ────────────────────────────────────────────────────────────

def draw_rounded_rect(img, pt1, pt2, color, radius=12, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    if thickness == -1:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                       (x1+radius, y2-radius), (x2-radius, y2-radius)]:
            cv2.circle(img, (cx, cy), radius, color, -1)
    else:
        cv2.rectangle(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
        cv2.rectangle(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
        cv2.rectangle(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
        cv2.rectangle(img, (x2, y1+radius), (x2, y2-radius), color, thickness)


def draw_panel(frame, x, y, w, h):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x+w, y+h), C_PANEL, -1)
    cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)
    cv2.rectangle(frame, (x, y), (x+w, y+h), C_BORDER, 1)


def draw_confidence_bar(frame, x, y, w, h, value, color=C_ACCENT):
    cv2.rectangle(frame, (x, y), (x+w, y+h), (40, 45, 52), -1)
    fill_w = int(w * min(value, 1.0))
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y+h), color, -1)
    cv2.rectangle(frame, (x, y), (x+w, y+h), C_BORDER, 1)


def put_text_centered(frame, text, cx, y, font, scale, color, thickness=1):
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(frame, text, (cx - tw//2, y + th//2),
                font, scale, color, thickness, cv2.LINE_AA)


def draw_landmark_dot(frame, x, y, active=False):
    color = C_ACCENT if active else C_ACCENT2
    cv2.circle(frame, (x, y), 5, color, -1)
    cv2.circle(frame, (x, y), 7, color, 1)


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    device = get_device()

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at {MODEL_PATH}")
        print("[ERROR] Run train_model.py first!")
        return

    print(f"[INFO] Loading model from {MODEL_PATH}")
    model = load_model(MODEL_PATH, device)
    print("[INFO] Model loaded. Starting camera...")

    # Camera — optimized for Windows 60FPS
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_FPS,          60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    smoother     = PredictionSmoother()
    word_builder = WordBuilder()

    # GPU warmup
    if device.type == 'cuda':
        with torch.no_grad():
            dummy = torch.zeros(1, 63).to(device)
            for _ in range(10):
                model(dummy)
        torch.cuda.synchronize()
        print("[GPU] Warmup done. RTX 4060 ready.")

    # FPS tracking
    fps_buffer = collections.deque(maxlen=30)
    prev_time  = time.perf_counter()

    screenshot_dir = "screenshots"
    os.makedirs(screenshot_dir, exist_ok=True)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.75,
        min_tracking_confidence=0.65,
        model_complexity=0          # 0 = fastest, enough for landmarks
    ) as hands:

        print(f"[READY] Window opening... Press Q to quit")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, CAM_WIDTH, CAM_HEIGHT)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Camera read failed")
                break

            curr_time = time.perf_counter()
            dt = curr_time - prev_time
            prev_time = curr_time
            fps_buffer.append(1.0 / max(dt, 1e-6))
            fps = np.mean(fps_buffer)

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            # Panel dimensions
            panel_w    = 280
            cam_w      = w - panel_w
            panel_x    = cam_w
            panel_y    = 0
            panel_h    = h

            # ── MediaPipe inference ──────────────────────────────────────────
            rgb = cv2.cvtColor(frame[:, :cam_w], cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            detected_letter = None
            confidence      = 0.0
            hand_detected   = False

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    hand_detected = True

                    # Draw custom skeleton on camera portion only
                    mp_drawing.draw_landmarks(
                        frame[:, :cam_w],
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        HAND_LANDMARK_STYLE,
                        HAND_CONNECTION_STYLE
                    )

                    # ── PyTorch GPU inference ──────────────────────────────
                    features = extract_landmarks(hand_landmarks)
                    tensor   = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device, non_blocking=True)

                    with torch.no_grad():
                        if device.type == 'cuda':
                            with torch.cuda.amp.autocast():
                                logits = model(tensor)
                        else:
                            logits = model(tensor)

                        probs       = torch.softmax(logits, dim=1)
                        top_conf, top_idx = probs.topk(3, dim=1)

                    detected_letter = LETTERS[top_idx[0][0].item()]
                    confidence      = top_conf[0][0].item()

                    smoother.update(detected_letter, confidence)

            stable_letter, stable_conf = smoother.get_stable()
            letter_added = False

            if stable_letter and hand_detected and stable_conf >= CONFIDENCE_THRESH:
                letter_added = word_builder.update(stable_letter, stable_conf)
            elif not hand_detected:
                smoother.clear()
                word_builder.last_letter = None
                word_builder.hold_count = 0

            # ── Draw right panel ─────────────────────────────────────────────
            draw_panel(frame, panel_x, 0, panel_w, panel_h)

            # Header
            cv2.putText(frame, "ASL DETECTOR", (panel_x + 16, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_MUTED, 1, cv2.LINE_AA)
            cv2.putText(frame, "RTX 4060 GPU", (panel_x + 16, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_ACCENT2, 1, cv2.LINE_AA)
            cv2.line(frame, (panel_x + 12, 56), (panel_x + panel_w - 12, 56), C_BORDER, 1)

            # Big letter display
            letter_y = 160
            letter_display = stable_letter if stable_letter else "-"
            letter_color   = C_ACCENT if (stable_conf >= CONFIDENCE_THRESH and hand_detected) else C_MUTED
            put_text_centered(frame, letter_display,
                              panel_x + panel_w//2, letter_y,
                              cv2.FONT_HERSHEY_SIMPLEX, 4.5, letter_color, 6)

            # Confidence bar + label
            conf_y = 240
            cv2.putText(frame, "CONFIDENCE", (panel_x + 16, conf_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_MUTED, 1, cv2.LINE_AA)
            draw_confidence_bar(frame, panel_x + 16, conf_y + 8, panel_w - 32, 10,
                                stable_conf, C_ACCENT)
            conf_pct = f"{stable_conf*100:.0f}%"
            cv2.putText(frame, conf_pct, (panel_x + panel_w - 50, conf_y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_TEXT, 1, cv2.LINE_AA)

            # Hold progress bar
            prog_y = conf_y + 36
            cv2.putText(frame, "HOLD PROGRESS", (panel_x + 16, prog_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, C_MUTED, 1, cv2.LINE_AA)
            progress = word_builder.get_progress()
            draw_confidence_bar(frame, panel_x + 16, prog_y + 8, panel_w - 32, 8,
                                progress, C_ACCENT2)
            cv2.line(frame, (panel_x + 12, prog_y + 28),
                     (panel_x + panel_w - 12, prog_y + 28), C_BORDER, 1)

            # Word builder section
            word_y = prog_y + 52
            cv2.putText(frame, "WORD BUILDER", (panel_x + 16, word_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_MUTED, 1, cv2.LINE_AA)

            word = word_builder.get_word()
            word_display = word if word else "..."
            # Word shown in chunks of 10
            chunk_size = 10
            for i, chunk_start in enumerate(range(0, max(len(word_display), 1), chunk_size)):
                chunk = word_display[chunk_start:chunk_start + chunk_size]
                word_col = C_TEXT if word else C_MUTED
                cv2.putText(frame, chunk, (panel_x + 16, word_y + 28 + i * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, word_col, 2, cv2.LINE_AA)

            # Status at bottom of panel
            status_y = h - 110
            cv2.line(frame, (panel_x + 12, status_y - 10),
                     (panel_x + panel_w - 12, status_y - 10), C_BORDER, 1)

            # Hand status
            hand_dot_color = C_ACCENT2 if hand_detected else C_WARNING
            cv2.circle(frame, (panel_x + 20, status_y + 6), 5, hand_dot_color, -1)
            hand_status = "Hand detected" if hand_detected else "No hand"
            cv2.putText(frame, hand_status, (panel_x + 32, status_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_TEXT, 1, cv2.LINE_AA)

            # FPS
            fps_color = C_ACCENT2 if fps >= 25 else (C_WARNING if fps < 15 else C_TEXT)
            cv2.putText(frame, f"{fps:.0f} FPS", (panel_x + 16, status_y + 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, fps_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"GPU: {device.type.upper()}", (panel_x + 90, status_y + 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_MUTED, 1, cv2.LINE_AA)

            # Controls reminder
            controls_y = h - 56
            cv2.line(frame, (panel_x + 12, controls_y - 8),
                     (panel_x + panel_w - 12, controls_y - 8), C_BORDER, 1)
            for i, txt in enumerate(["SPACE: clear  ENTER: speak", "S: screenshot  Q: quit"]):
                cv2.putText(frame, txt, (panel_x + 12, controls_y + i * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_MUTED, 1, cv2.LINE_AA)

            # ── Camera overlay ────────────────────────────────────────────────
            # Top bar overlay on camera
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (cam_w, 38), C_BG, -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
            cv2.putText(frame, "LIVE", (12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_WARNING, 1, cv2.LINE_AA)
            cv2.circle(frame, (44, 20), 5, C_WARNING, -1)
            cv2.putText(frame, "ASL Sign Language Detector  |  University of North Texas",
                        (60, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_MUTED, 1, cv2.LINE_AA)

            # Letter-added flash
            if letter_added:
                flash = frame.copy()
                cv2.rectangle(flash, (0, 0), (cam_w, h), C_ACCENT2, -1)
                cv2.addWeighted(flash, 0.08, frame, 0.92, 0, frame)

            # Divider line between cam and panel
            cv2.line(frame, (cam_w, 0), (cam_w, h), C_BORDER, 1)

            cv2.imshow(WINDOW_NAME, frame)

            # ── Key controls ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):     # Q or ESC
                break
            elif key == ord(' '):          # SPACE = clear word
                word_builder.clear()
                smoother.clear()
            elif key == 8:                 # BACKSPACE
                word_builder.backspace()
            elif key == 13:                # ENTER = speak
                word = word_builder.get_word()
                if word:
                    try:
                        import pyttsx3
                        engine = pyttsx3.init()
                        engine.say(word)
                        engine.runAndWait()
                    except ImportError:
                        print(f"[SPEAK] {word}  (install pyttsx3 for audio)")
            elif key == ord('s'):          # S = screenshot
                ts = time.strftime("%Y%m%d_%H%M%S")
                path = os.path.join(screenshot_dir, f"asl_{ts}.png")
                cv2.imwrite(path, frame)
                print(f"[SCREENSHOT] Saved to {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("[DONE] App closed.")


if __name__ == "__main__":
    main()
