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
- [x] Dec 6: Label checks: 203 relabeled with sound, 100 muted, both blind: 303/303 agree
- [x] Dec 3-9: Features: even time grid, smoothing, release interpolation, shot table
- [x] Dec 9-10: Power simulation (with a failed check caught and fixed) and shots-needed simulation
- [x] Dec 11: A1/A2 best form, A4 consistency, A5 hot hand, A6 warm-up and fatigue
- [x] Dec 13: M1/M2 leakage cost, reliability (stance jitter, timing, camera angle), A3 comparison
- [x] Dec 13: README figures, demo GIF, pose figure, README

## Next
- [ ] Study guide: walk through the whole codebase and the analyses
- [ ] M3 (optional): ball model trained with random frames, to show what it would have hidden

## Part 2: a better data set
- [ ] More sessions and more shooters
- [ ] A second camera behind the shooter, for left-right misses
- [ ] 240 fps, so the release moment is sharper
- [ ] A controlled experiment (A-B-B-A), so a cause can be tested, not only a correlation
- [ ] Data set with a DOI (Zenodo)
- [ ] Write-up as a preprint (SportRxiv)

## Later
- [ ] "Try it on your video": a web demo (Gradio first, React later) that finds shots and releases in a new video and writes a consistency report
- [ ] Automatic make/miss from ball and rim
- [ ] FastAPI + SQLite backend
- [ ] Automatic shooter region with YOLO person detection
- [ ] Docker image and docker compose for the backend
- [ ] Wrap pose landmarker and its running mode in a class (when a third use appears)
- [ ] Audio make/miss model (not needed while every shot is labeled by hand)