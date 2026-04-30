Posture Analysis — Improved

This workspace contains an improved posture analysis script `main.py`.

Quick start

1. Create a virtual environment and install requirements:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the analyzer on a video:

```powershell
python main.py --video videos/push-up_16.mp4
```

3. Use `--exercise pushup` or `--exercise squat` to force exercise type.

Output

- CSV report saved into `outputs/` with per-rep metrics: score, feedback, duration, angles.

Notes

- The script uses Mediapipe Tasks PoseLandmarker; ensure `pose_landmarker.task` exists in the workspace or pass `--model`.
- Smoothing and scoring heuristics are configurable via `--smooth` and CLI flags.
