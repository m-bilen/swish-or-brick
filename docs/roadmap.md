# Roadmap

## Done
- [x] Data collection: 8 sessions, ~1000 shots each (Mehmet, father)
- [x] Setup: Python, venv, Git, GitHub, CI
- [x] Video reading, frame-by-frame player, landmark viewer
- [x] Pose extraction (MediaPipe heavy) with fixed shooter region
- [x] Landmark quality report
- [x] Session log with fps and shooter boundaries
- [x] Shot detection: wrist above nose, catches removed by elbow extension
- [x] Manual release frames: 67 shots, every session and both shooters
- [x] Quality report independent of camera distance and fps
- [x] Shot detection reviewed: false shots (rebounds, gestures) and long shots documented
- [x] Pretrained YOLO comparison: yolo26m at 640 finds the ball in 91% of frames around release
- [x] Release detection: 67/67 within 2 frames of manual labels, rebounds and gestures rejected
- [x] Fine-tuned yolo26n: same release accuracy as yolo26m, 4.4x faster on CPU
- [x] Release for all shots: 2033 found, 36/36 unseen shots within 2 frames in a blind check
- [x] Nov 26: Knee window check (16 shots per shooter, no labels), then freeze the analysis plan (git tag prereg-v1)
- [x] Nov 27-Dec 2: Labeling tool: plays each shot with sound, muted mode; made / missed / not a shot / can't tell
- [x] Nov 27-Dec 2: Make/miss labels for all sessions, in sittings of at most ~400 shots

## Next (January release)
- [ ] Dec 2-3: Label checks: 10% relabeled with sound, 100 shots relabeled muted, both blind
- [ ] Dec 3-9: Features: even time grid, smoothing, release interpolation, reliability (timing, stance jitter), camera angle check, shot table
- [ ] Dec 10-Jan 5: Analyses A1-A5 (see analysis_plan.md)
- [ ] Jan 6-12: Findings, plots, README, demo GIF

## Later
- [ ] "Try it on your video": one command that finds shots and releases in a new video and writes an HTML consistency report
- [ ] Experiment (A-B-B-A): only if A1/A2 find a range that holds (analysis_plan.md, section 8)
- [ ] Automatic make/miss from ball and rim
- [ ] FastAPI + SQLite backend
- [ ] Automatic shooter region with YOLO person detection
- [ ] Docker image and docker compose for the backend
- [ ] React results page on GitHub Pages
- [ ] Wrap pose landmarker and its running mode in a class (when a third use appears)
- [ ] Audio make/miss model (not needed while every shot is labeled by hand)