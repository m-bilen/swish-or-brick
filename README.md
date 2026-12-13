# Swish or Brick

**What decides a free throw?** I filmed 2,027 of my own free throws and my
father's, tracked our bodies and the ball in every frame, and tested which
parts of the motion go with a make. The analysis plan was written and frozen
before a single make/miss label existed.

![tests](https://github.com/m-bilen/swish-or-brick/actions/workflows/tests.yml/badge.svg)

<p align="center">
  <img src="docs/figures/demo.gif" alt="Mehmet and Selçuk shooting side by side: pose skeleton, ball track, deepest knee bend, release and result" width="726">
</p>
<p align="center"><sub>Two shots from the same session, synced at release, half speed. MediaPipe pose,
fine-tuned YOLO ball tracking, release found automatically. Two single shots: the averages differ (see
<a href="#5-two-different-styles">Two different styles</a>).</sub></p>

## The short version

| Question | Answer |
|---|---|
| Is there a "right" elbow, knee or release height? | **No.** No feature has a best range that holds in new sessions, for either of us. |
| Does consistency matter? | **Yes.** A shot that differs from *that day's* usual form goes in less often: **−3.4 points per 1 SD** (95% CI −5.3 to −1.3, p = 0.032). |
| Is there a hot hand? | **No reliable one.** Once streak bias is accounted for, the pre-registered test gives p = 0.15. |
| Does the make rate change during a session? | **Mehmet warms up** (+10 points per 100 shots, p = 0.010); Selçuk is flat from the first shot. |
| Do we shoot the same way? | **No.** Selçuk loads with his legs and lifts the ball early; Mehmet lifts it with his arm. |
| How many shots would a "best angle" study need? | About **1,300–1,800 per shooter** to find a +20 point effect, **5,000+** for +10 points. |

> **The one-line answer:** there is no universal correct form; what goes with a
> make is repeating your own motion that day.

---

## How it works

```mermaid
flowchart LR
    A[Phone video<br/>side view, 30/60 fps] --> B[MediaPipe pose<br/>33 landmarks per frame]
    B --> C[Shot detection<br/>wrist above nose,<br/>elbow opens past 150°]
    A --> D[Fine-tuned YOLO<br/>ball in every shot window]
    C --> E[Release moment<br/>ball leaves the fingertip]
    D --> E
    E --> F[7 features<br/>at release and the dip]
    G[Make / miss<br/>labeled by hand] --> H[Shot table<br/>2,027 shots]
    F --> H
    H --> I[Pre-registered analyses<br/>held-out sessions,<br/>block shuffles, Holm]
```

- **Pose:** MediaPipe heavy model, run on a fixed square around the shooter (it could not find a small person in the full frame).
- **Shots:** a shot starts when the right wrist goes above the nose and the elbow opens past 150°. Catching a pass lifts the wrist too, but keeps the elbow bent.
- **Ball:** a YOLO model fine-tuned on 1,568 reviewed crops. It matched the large pretrained model on every exam shot and is 4.4× faster on CPU.
- **Release:** the first moment the ball is more than 1.15 ball sizes from the index finger and stays away for 100 ms. **103 of 103 unseen shots** were within 2 frames of hand labels.
- **Features** (measured on an even time grid, so 30 and 60 fps measure the same thing): elbow angle, upper-arm angle, release height, wrist speed and trunk lean at release; the deepest knee bend; and the time from the deepest knee bend to release.

## The data

- **8 sessions**, 4 days in November 2026, same spot, camera on the side at 6–9 m.
- **2,027 shots:** Mehmet 1,012 (47.4% made), Selçuk (Mehmet's father) 1,015 (56.7% made).
- 6 sessions at 60 fps, 2 at 30 fps.
- **Labels checked twice, blind, a day later:** 203 shots re-labeled with sound and 100 with the sound off. **303 of 303 agreed.**

---

## Findings

### 1. Consistency beats any "correct" angle

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/consistency-dark.png">
  <img src="docs/figures/consistency-light.png" alt="Make rate falls from the most typical to the most unusual fifth of shots for both shooters" width="760">
</picture>
</p>

For every shot, each feature is turned into a z-score against **that shooter's
median that session** (robust: median and MAD). The average |z| over the 7
features says how unusual the shot was for that day.

- **Main test:** −3.4 points per 1 SD of unusualness (95% CI −5.3 to −1.3), p = 0.032, block-shuffle test, 1,847 shots with all 7 features.
- **It holds across versions:**

| Version | Effect per 1 SD | p |
|---|---|---|
| 7 features (main) | −3.4 | 0.032 |
| 5 features without the knee (2,003 shots) | −4.1 | 0.005 |
| Mahalanobis distance (correlated features not counted twice) | −3.9 | 0.006 |
| 60 fps sessions only | −3.4 | – |
| 30 fps sessions only | −4.1 | – |
| Against the shooter's *other* sessions | −3.1 | 0.066 |

- One feature at a time (secondary, uncorrected), wrist speed is the strongest: −3.4 points per SD, p = 0.013.
- The squared term is negative for **all 7 features**: going too far in either direction hurts.
- The effect is weakest against the other sessions. That version also mixes in camera angle differences between days, so it cannot separate the two.
- The raw make rates by fifth zig-zag (each point is 170–235 shots). The claim rests on the model, not on any single point.

### 2. No universal best range

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/best_range-dark.png">
  <img src="docs/figures/best_range-light.png" alt="Forest plot: every feature's best-range gain in held-out sessions crosses zero" width="760">
</picture>
</p>

- **The test:** for each feature, the best fifth of shots is chosen on 7 sessions and checked on the 8th, repeated for every session.
- **No feature passes Holm** for either shooter.
- **All 7 features together don't help either.** A logistic regression on all 7 does not beat a model that only knows the shot number: AUC gain −0.004 for Mehmet (p = 0.44) and −0.010 for Selçuk (p = 0.97).
- Mehmet's upper-arm angle shows the trap clearly: the "best" fifth from training was **8.7 points worse** in new sessions. Whatever looks best one day is not best the next, which fits finding 1.
- **What is ruled out:** large effects only. The upper ends of the intervals are about +15 points for Mehmet's elbow and below +10 for most features (see [finding 6](#6-how-many-shots-would-you-need)).

### 3. No hot hand

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hot_hand-dark.png">
  <img src="docs/figures/hot_hand-light.png" alt="Observed make-rate difference after makes vs misses, next to what a shooter without a hot hand would show" width="760">
</picture>
</p>

- **Mehmet**, after a make vs after a miss: +7.0 points. But shuffled data with no hot hand already gives +2.8 (in short sequences the raw comparison is biased; Miller and Sanjurjo, 2018). p = 0.155.
- After 2 makes: +14.5, p = 0.011. This is a secondary comparison, not corrected, and the next point explains it.
- **Mehmet warms up** (finding 4), so his makes cluster late in a session and look streaky. Selçuk does not warm up, and his differences are all slightly negative.
- **Rhythm:** we both shoot about **1.2 s sooner after a make** (p = 0.0002), most likely because the ball comes back faster from the net than from a miss. With this wait time in the model, Mehmet's difference drops to +5.9 (p = 0.28).

### 4. Mehmet warms up; Selçuk starts warm

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/warm_up-dark.png">
  <img src="docs/figures/warm_up-light.png" alt="Make rate over the session: Mehmet rises, Selçuk stays flat" width="760">
</picture>
</p>

- **Mehmet:** +10.1 points per 100 shots (95% CI 1.8 to 18.9), p = 0.010.
- **Selçuk:** −0.9 points (−8.6 to 6.7), p = 0.82.
- The average form barely moves during a session. The one clear shift is Selçuk's wrist speed, which drops by the end. So *why* Mehmet improves is open. A rising consistency is a guess, not tested.
- An exploratory check (added after seeing the data, so only a lead) found that Mehmet's 20-shot blocks differ more than chance (ratio 1.5, p = 0.011). This is most likely the same warm-up.

### 5. Two different styles

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/poses-dark.png">
  <img src="docs/figures/poses-light.png" alt="Median stick figures: at the deepest knee bend Selçuk already has the ball by his head; at release the two nearly overlap" width="700">
</picture>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/styles-dark.png">
  <img src="docs/figures/styles-light.png" alt="Selçuk minus Mehmet for each feature" width="760">
</picture>
</p>

Both of us were filmed together, so differences are taken within each session,
and the camera angle cancels out.

- **Selçuk bends 16° deeper** (95% CI 13 to 20) and at the bottom of the dip already holds the ball above his head.
- **Mehmet's hands are lower at that moment**, in front of his face with the elbow still pointing down, so his arm does more of the lifting. He releases higher (+0.29 torso lengths), with a straighter elbow (+7.8°) and a faster wrist (+0.65 torso lengths/s).
- At release the two poses nearly overlap: **different preparation, similar release.**
- Selçuk makes more shots, but with two people this says nothing about which style is better.
- The stick figures are each joint's median taken separately, so limb lengths are approximate.

### 6. How many shots would you need?

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/shots_needed-dark.png">
  <img src="docs/figures/shots_needed-light.png" alt="Power curves: chance of finding a best range by number of shots per shooter" width="760">
</picture>
</p>

- **The simulation:** made-up outcomes with a known effect planted in the real features, sent through the real test code. Every session's shots were repeated 1–8 times.

| Planted effect | 80% chance at | With Holm over 7 features |
|---|---|---|
| +20 points | 1,300 (Mehmet) / 1,800 (Selçuk) shots | 2,500 / 3,300 |
| +10 points | 5,000 / 6,700 | 8,000 / more than 8,000 |

- With about 1,000 shots each, only very large effects were within reach. So "no best range" means **no large one**, not none at all.
- The first version of this simulation was wrong: with no planted effect it reported 26% false positives instead of 5%. The check caught it before any real result was seen, and the fix is [documented](docs/decision.md).

---

## How far can the numbers be trusted?

### Leakage: what a wrong split would have shown

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/leakage-dark.png">
  <img src="docs/figures/leakage-light.png" alt="Pooled AUC with held-out sessions vs a random split" width="560">
</picture>
</p>

- Every model is tested on **whole sessions it never saw**. Shots from the same day share light, camera position and mood, so a random split leaks that day into training.
- Here, a random split raised AUC by **+0.01 to +0.03 in all 4 models**. That was enough to push Selçuk's random forest from below chance (0.476) to above it (0.507).
- **Ball direction after release** (launch angle, available for 100% of shots) is information a real predictor could never have. Adding it barely helped. A side camera cannot see left–right misses, so part of what decides a shot is not in this data at all.

### Measurement noise

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/timing-dark.png">
  <img src="docs/figures/timing-light.png" alt="How much a one-frame release error moves each feature, relative to shot-to-shot spread" width="760">
</picture>
</p>

- **Standing still**, the pose model is calm: elbow jitter 0.2–1.2°.
- **The camera angle was the same across sessions:** shoulder separation was 0.65–0.72 torso lengths in every recording.
- **Timing is the weak spot:** at 60 fps, moving the release by one frame changes the elbow angle by 7.7°. That is 2.6 times the normal shot-to-shot difference, and 4.8 times at 30 fps. Knee depth and trunk lean are not affected.
- **What this means:**
  - Noise weakens real links, it does not create them. So the consistency effect is, if anything, **underestimated**.
  - The null results for the elbow and release height could partly be noise. Knee depth and trunk lean, though, are measured well and still show no best range.
  - The hot hand and warm-up results use only make/miss and shot order, so pose noise does not touch them.

---

## Honesty

- **Pre-registered:** the [analysis plan](docs/analysis_plan.md) was frozen as git tag [`prereg-v1`](https://github.com/m-bilen/swish-or-brick/tree/prereg-v1) before any make/miss label existed. Every later change is listed under *Deviations*, with its date and reason.
- **Every decision and mistake** is in [docs/decision.md](docs/decision.md), written before the result it affects. Examples: wrong manual labels that release detection exposed, a seeking bug caused by variable frame rate, and the failed power check.
- **Exploratory work is labeled as such** and never reported as a finding.
- **The labels were checked and the release detection was tested** on shots the models never saw.

## Limitations

- **Two shooters.** Nothing here is a rule for other people. It is a method plus two case studies.
- **One side camera.** It cannot see left–right misses or the ball at the rim.
- **30/60 fps** blurs the release moment. The features that depend on it carry timing noise.
- **Free throws without a jump** only.
- **Correlation, not cause.** Unusual shots miss more often; this does not show that forcing consistency would raise the make rate.

## Reproduce

```bash
git clone https://github.com/m-bilen/swish-or-brick
cd swish-or-brick
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                # the full test suite
```

The shot table (`data/shots_table.csv`), the labels and the ball detections are
in the repo, so every analysis runs without the videos:

```bash
python -m swish_or_brick.results       # A1/A2: best form (slow: 10,000 refits)
python -m swish_or_brick.consistency   # A4
python -m swish_or_brick.hot_hand      # A5
python -m swish_or_brick.fatigue       # A6
python -m swish_or_brick.compare       # A3
python -m swish_or_brick.leakage       # M1/M2
python -m swish_or_brick.simulate needed
python -m swish_or_brick.figures       # every chart in this README
```

Pose extraction, the reliability checks and the demo GIF also need the raw
videos and landmark files. Those are not in the repo, because they are large
and show people.

## What's next

**Part 2: a better data set**
- More sessions and shooters, a second camera behind the shooter (left–right misses), 240 fps for the release.
- A controlled experiment (A‑B‑B‑A design), so a cause can be tested, not only a correlation.
- Publish the data set with a DOI (Zenodo) and write it up as a preprint (SportRxiv).

**Later**
- "Try it on your own video": a web demo (Gradio first, React later) that finds shots and releases and writes a consistency report.
- Automatic make/miss from the ball and the rim.

See the full [roadmap](docs/roadmap.md).

## Links

- [Analysis plan](docs/analysis_plan.md): questions and tests, frozen before the results
- [Decisions](docs/decision.md): every choice and mistake, with the reason
- [Roadmap](docs/roadmap.md)

License: AGPL-3.0
