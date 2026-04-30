import os
import cv2
import mediapipe as mp
import numpy as np
import csv
import time
import argparse
from collections import deque
from statistics import mean


# ----------------------------
# Utilities & config
# ----------------------------
os.makedirs("outputs", exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="Posture analysis — improved")
    p.add_argument("--video", "-v", default="videos/squat_1.mov",
                   help="Path to video file or 'camera' for webcam")
    p.add_argument("--model", "-m", default=os.path.join(os.path.dirname(__file__), "pose_landmarker.task"),
                   help="Path to pose_landmarker.task")
    p.add_argument("--smooth", type=int, default=5, help="Smoothing window for angles (frames)")
    p.add_argument("--exercise", "-e", default=None, help="Force exercise type: pushup/squat")
    return p.parse_args()


args = parse_args()
video_path = args.video
smooth_k = max(1, args.smooth)

print(f"Video path: {video_path}")
print(f"Video exists: {os.path.exists(video_path)}")
print(f"Smoothing window: {smooth_k} frames")


# ----------------------------
# Auto detect exercise if not forced
# ----------------------------
if args.exercise:
    EXERCISE = args.exercise.lower()
else:
    if "push" in video_path.lower():
        EXERCISE = "pushup"
    elif "squat" in video_path.lower():
        EXERCISE = "squat"
    else:
        EXERCISE = "unknown"

print("Detected Exercise:", EXERCISE)


# ----------------------------
# Mediapipe landmarker (Tasks API)
# ----------------------------
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=args.model),
    running_mode=VisionRunningMode.VIDEO,
)

landmarker = PoseLandmarker.create_from_options(options)


# ----------------------------
# Angle utils with smoothing
# ----------------------------

def calculate_angle(a, b, c):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle


# ----------------------------
# SmoothedTracker for angles
# ----------------------------
class SmoothedTracker:
    def __init__(self, window):
        self.window = window
        self.deques = {}

    def update(self, key, value):
        if key not in self.deques:
            self.deques[key] = deque(maxlen=self.window)
        self.deques[key].append(value)
        return mean(self.deques[key])


tracker = SmoothedTracker(smooth_k)


# ----------------------------
# Video source
# ----------------------------
if video_path.lower() in ("camera", "cam", "0"):
    cap = cv2.VideoCapture(0)
    print("Using webcam (camera 0)")
else:
    cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video FPS: {fps}, Total frames: {total_frames}")


# ----------------------------
# Rep detection, scoring and UI state
# ----------------------------
rep_count = 0
stage = "up"
rep_in_progress = False
rep_cooldown = 0
current_rep = {
    "start_frame": None,
    "end_frame": None,
    "min_angle": 180,
    "max_angle": 0,
    "frames": 0,
}
rep_records = []
frame_idx = 0


def score_rep(ex, min_ang, max_ang, duration):
    score = 100
    feedback = []
    # Range-of-motion checks (exercise-specific)
    if ex == "pushup":
        # ideal min elbow angle <= 80
        if min_ang > 95:
            score -= 40
            feedback.append("Incomplete depth")
        elif min_ang > 80:
            score -= 15
            feedback.append("Go lower")
    elif ex == "squat":
        # ideal knee angle <= 100
        if min_ang > 120:
            score -= 40
            feedback.append("Not deep enough")
        elif min_ang > 100:
            score -= 15
            feedback.append("Go deeper")

    # Speed check: penalize reps that are too fast (<0.5s)
    if duration < 0.5:
        score -= 20
        feedback.append("Too fast")
    elif duration > 4.0:
        score -= 10
        feedback.append("Too slow")

    feedback_str = ", ".join(feedback) if feedback else "Perfect rep"
    return max(0, score), feedback_str


# ----------------------------
# UI helpers
# ----------------------------
def draw_panel(img, rep_count, last_score, avg_score, feedback_lines, ang, stage, rep_in_progress, min_ang, max_ang):
    h, w = img.shape[:2]
    panel_w = 360
    x0 = w - panel_w - 10
    cv2.rectangle(img, (x0, 10), (w - 10, h - 10), (30, 30, 30), -1)
    cv2.putText(img, f"{EXERCISE.upper()} ANALYZER", (x0 + 10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img, f"Reps: {rep_count}", (x0 + 10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Angle display
    ang_color = (0, 200, 200) if stage == 'down' else (200, 100, 0)
    cv2.putText(img, f"Angle: {int(ang)}°", (x0 + 10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ang_color, 2)
    cv2.putText(img, f"Stage: {stage.upper()}", (x0 + 10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 100), 2)
    
    if rep_in_progress:
        cv2.putText(img, f"Min: {int(min_ang)}°  Max: {int(max_ang)}°", (x0 + 10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 2)
        y = 185
    else:
        y = 160
    
    cv2.putText(img, f"Last: {last_score}", (x0 + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(img, f"Avg: {avg_score:.1f}", (x0 + 10, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    y = y + 60
    cv2.putText(img, "Feedback:", (x0 + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    y += 25
    for line in feedback_lines[-4:]:
        cv2.putText(img, line, (x0 + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        y += 18


# ----------------------------
# Main loop
# ----------------------------
last_scores = []
last_feedbacks = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_image, frame_idx)

    if rep_cooldown > 0:
        rep_cooldown -= 1

    h, w = frame.shape[:2]

    if result.pose_landmarks:
        lm = result.pose_landmarks[0]

        def get_point(i):
            return (lm[i].x * w, lm[i].y * h)

        shoulder = get_point(11)
        elbow = get_point(13)
        wrist = get_point(15)
        hip = get_point(23)
        knee = get_point(25)
        ankle = get_point(27)

        elbow_angle = calculate_angle(shoulder, elbow, wrist)
        knee_angle = calculate_angle(hip, knee, ankle)
        hip_angle = calculate_angle(shoulder, hip, knee)

        # smooth angles
        elbow_angle_s = tracker.update('elbow', elbow_angle)
        knee_angle_s = tracker.update('knee', knee_angle)
        hip_angle_s = tracker.update('hip', hip_angle)

        # choose metric based on exercise
        if EXERCISE == 'pushup':
            ang = elbow_angle_s
            up_thresh = 130   # Extended arm
            down_thresh = 60  # Very low for shallow push-ups
        elif EXERCISE == 'squat':
            ang = knee_angle_s
            up_thresh = 160
            down_thresh = 110
        else:
            ang = elbow_angle_s
            up_thresh = 130
            down_thresh = 60

        # determine current stage
        if ang > up_thresh:
            current_stage = 'up'
        elif ang < down_thresh:
            current_stage = 'down'
        else:
            current_stage = stage

        # stage transitions
        if stage == 'up' and current_stage == 'down':
            # start rep
            rep_in_progress = True
            current_rep = {'start_frame': frame_idx, 'end_frame': None, 'min_angle': ang, 'max_angle': ang, 'frames': 1}

        if rep_in_progress:
            current_rep['frames'] += 1
            current_rep['min_angle'] = min(current_rep['min_angle'], ang)
            current_rep['max_angle'] = max(current_rep['max_angle'], ang)

        if stage == 'down' and current_stage == 'up' and rep_in_progress and rep_cooldown == 0:
            # end rep
            rep_in_progress = False
            current_rep['end_frame'] = frame_idx
            duration = max(0.0, (current_rep['end_frame'] - current_rep['start_frame']) / max(1.0, cap.get(cv2.CAP_PROP_FPS) or 30.0))
            score, feedback = score_rep(EXERCISE, current_rep['min_angle'], current_rep['max_angle'], duration)
            rep_count += 1
            rep_cooldown = int((cap.get(cv2.CAP_PROP_FPS) or 30.0) * 0.3)
            rep_records.append({
                'rep': rep_count,
                'score': score,
                'feedback': feedback,
                'start_frame': current_rep['start_frame'],
                'end_frame': current_rep['end_frame'],
                'duration': duration,
                'min_angle': current_rep['min_angle'],
                'max_angle': current_rep['max_angle'],
            })
            last_scores.append(score)
            last_feedbacks.append(f"#{rep_count}: {feedback or 'Good'}")

        stage = current_stage

        # draw skeleton connections then keypoints
        # Try to get canonical POSE_CONNECTIONS; if unavailable, use a fallback list of key pairs
        connections = None
        try:
            connections = mp.solutions.pose.POSE_CONNECTIONS
        except Exception:
            connections = None

        if not connections:
            # Fallback connections (BlazePose-style indices)
            connections = [
                (11, 13), (13, 15),  # left arm
                (12, 14), (14, 16),  # right arm
                (11, 12),  # shoulders
                (23, 24),  # hips
                (11, 23), (12, 24),  # shoulders to hips
                (23, 25), (25, 27),  # left leg
                (24, 26), (26, 28),  # right leg
                (11, 21), (12, 22),  # shoulders to hands/face area
            ]

        # Draw connections (handles both enum pairs and index pairs)
        for conn in connections:
            try:
                a = conn[0].value if hasattr(conn[0], 'value') else conn[0]
                b = conn[1].value if hasattr(conn[1], 'value') else conn[1]
            except Exception:
                # If connections is a simple list of tuples
                a, b = conn

            if a is None or b is None:
                continue
            if a < len(lm) and b < len(lm):
                ax, ay = int(lm[a].x * w), int(lm[a].y * h)
                bx, by = int(lm[b].x * w), int(lm[b].y * h)
                cv2.line(frame, (ax, ay), (bx, by), (0, 150, 255), 2)

        for i, lm_pt in enumerate(lm):
            x, y = int(lm_pt.x * w), int(lm_pt.y * h)
            cv2.circle(frame, (x, y), 3, (0, 200, 0), -1)

        # show angle near joint
        cv2.putText(frame, f"Ang: {int(ang)}", (int(elbow[0]) + 5, int(elbow[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # Debug: show thresholds
        cv2.putText(frame, f"Thresholds: UP>{up_thresh} DOWN<{down_thresh}", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 100), 1)
        
        # Debug: every 30 frames, print current state
        if frame_idx % 30 == 0:
            print(f"[Frame {frame_idx}] Angle: {int(ang)}° Stage: {stage} Rep: {rep_count} InProgress: {rep_in_progress}")

    # Draw UI panel
    avg_score = mean(last_scores) if last_scores else 0
    last_score = last_scores[-1] if last_scores else 0
    draw_panel(frame, rep_count, int(last_score), avg_score, last_feedbacks, ang if result.pose_landmarks else 0, stage, rep_in_progress, current_rep.get('min_angle', 180), current_rep.get('max_angle', 0))

    cv2.imshow('AI Trainer', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break


cap.release()
cv2.destroyAllWindows()


# ----------------------------
# CSV OUTPUT
# ----------------------------
timestamp = int(time.time())
csv_path = f"outputs/{EXERCISE}_report_{timestamp}.csv"

with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Rep', 'Score', 'Feedback', 'StartFrame', 'EndFrame', 'Duration', 'MinAngle', 'MaxAngle'])
    for r in rep_records:
        writer.writerow([r['rep'], r['score'], r['feedback'], r['start_frame'], r['end_frame'], r['duration'], r['min_angle'], r['max_angle']])

detail_csv_path = f"outputs/{EXERCISE}_details_{timestamp}.csv"
print('CSV saved at:', csv_path)
print(f"Total reps detected: {rep_count}")
if rep_records:
    avg_score = mean([r['score'] for r in rep_records])
    print(f"Average score: {avg_score:.1f}")
else:
    print("No reps were recorded. Check:")