# Design decisions

- **Free throws instead of jump shots:** knee injury; also a more repeatable
  motion.
- **Fixed square region around the shooter:** MediaPipe could not detect a
  small person in the full 1920x1080 frame; cropping fixed this and excluded
  the rebounder.
- **Sequential frame reading:** phone videos have variable frame rate (dropped
  frames in every session, most in S03, S04 and S07; light alone does not
  explain it), so seeking by frame number landed on wrong frames.
- **Heavy pose model:** offline processing, so accuracy matters more than
  speed (~20 fps on CPU).
- **Manual make/miss labels instead of Whisper:** Whisper missed isolated
  one-word labels ("muz"/"elma") spoken 6-9 m from the phone, even with
  hotwords, VAD and an initial prompt.
- **Shot detection rule:** a shot is a period when the right wrist is above the
  nose (gaps < 120 ms merged, periods < 250 ms dropped) and the elbow opens to
  at least 150 degrees. Catching a pass usually lifts the wrist but keeps the
  elbow bent. Elbow angle at the wrist's highest point did not work: the
  father's wrist peaks at his set point, before the arm extends.
- **Manual labels are cross-checked against detection:** 4 of 58 manual
  release frames did not fall inside any detected shot. All 4 were labeling
  mistakes (no shot at that frame) and were corrected. Manual labels are not
  assumed to be error-free.
- **Pose jump threshold in body units:** a jump is a frame-to-frame speed above
  30 torso lengths per second (right shoulder to right hip, median per video).
  Torso length ranged from 99 to 151 px across videos, so a pixel threshold
  meant a different limit in each video. The 99th percentile of wrist speed was
  7-9 torso lengths/s in every video, at both 30 and 60 fps. 30 is about twice
  the fastest real wrist motion in a free throw.
- **Known false shots:** catching a rebound overhead with a straight arm, or
  pointing with the arm up, also opens the elbow past 150 degrees. Shots less
  than 3 s apart were reviewed: all were a rebound or a gesture next to a real
  shot (about 1-2% of detections). Not fixed in the pose rule: a catch and a
  shot look alike in pose but differ in ball direction. Release detection with
  the ball and manual review ("not a shot") remove them.
- **Long detections are real shots:** 3-4 s detections were a pause at the set
  point or a held follow-through. Release is searched in the whole window, not
  at its end.
- **Release frame (manual):** the first frame where a gap between the ball and
  the fingers is clearly visible. If the ball still seems to touch the fingers,
  the next frame is taken. So manual frames may be up to 1 frame later than the
  true release.
- **Manual release frames re-checked blind:** 20 shots (all 6 of S02 and 2
  random shots from every other session) were labeled again without seeing the
  old labels or the automatic result. Labels made after the rule was written
  matched within 1 frame (14 of 15 identical). The first 4 labels, made on the
  first day, were 3-4 frames early. All 20 re-labeled shots use the new label.
- **Gross label errors found by release detection:** with the original labels,
  64 of 67 automatic releases were within 2 frames. The 3 misses (all S03) were
  labeling mistakes: the manual frame showed the follow-through, after the ball
  was gone. They were re-labeled by the written rule, but not blind (the
  automatic frame had been seen). S03 had 7 wrong labels in total out of 15.
- **Release from ball-to-fingertip distance:** release is the first moment the
  ball center is more than 1.2 ball sizes (median per shot) from the right
  index finger and stays there for 100 ms, interpolated between frames. Ball
  from pretrained yolo26m at 640 in the shooter region extended up. Search
  window: detection start -200 ms to detection end +200 ms (a window around the
  wrist peak missed 3 of 67 releases). The leave-one-session-out threshold was
  1.15-1.2 in every fold. Rebounds 0/5 and gestures 0/2 got a release, real
  shots 9/9.
- **No audio label model:** every shot is labeled by hand, because make/miss
  is the target and a model's confident mistakes would enter the analysis
  without anyone seeing them. With that rule an audio model saves no labeling,
  so it was dropped. Blind re-labels measure label errors instead.
- **Fine-tune goal is CPU speed:** the full dataset with yolo26m takes about
  11 hours on this laptop's CPU. A fine-tuned small model should do it in about
  2 hours. Training runs on Colab.
- **Training frames for ball fine-tuning:** taken from shot start -300 ms to
  +500 ms, not the whole detection. In the whole detection, more than half of
  the frames came after the ball had left the region (teacher found a ball in
  46% of them). Release is about 80 ms after shot start for Mehmet but about
  480 ms for his father, who holds the ball at the set point. So the training
  window caught few frames after the father's release. The student still
  passed all 20 of his exam shots.
- **Fine-tuned yolo26n for the ball:** trained on 1568 reviewed crops from
  S01-S07, 100 epochs on a Colab T4 with default settings; the best epoch was
  picked on 320 crops from S08. On the release exam it matched yolo26m: 67/67
  within 2 frames (95% interval 94.6-100%), 64/64 on blind labels only, a
  release for 0 of 7 rebounds and gestures, 7/7 on S08 which it never trained
  on. Release threshold 1.15 (1.15-1.2 leave-one-session-out). Same CPU, same
  190 crops: 52 ms vs 228 ms per image (4.4x); with video reading included,
  about 3-3.5x.
- **Teacher quality:** on frames with a ball, the teacher's box was kept for
  83%, redrawn for 9% and missing for 8%. It almost never boxed a ball that was
  not there (3 frames).
- **Ball class from the model:** the code first asked for COCO class 32
  ("sports ball"). The fine-tuned model has a single class 0, so it found
  nothing. The ball class is now read from the model's own class names.
- **Release for every shot:** the fine-tuned yolo26n on every detection window
  (detection start -200 ms to end +200 ms), threshold 1.15: 2,033 of 2,073
  detections got a release, in about 2.5 hours on CPU.
- **Full-run audit:** 9 releases came less than 3 s after another release, in
  6 sequences. In all 6, a rebound had got a release, so rebound rejection is
  not perfect (0/5 on the exam was a small sample). Every rebound that gets a
  release sits within 3 s of a real shot, so this check finds them, and
  make/miss labeling marks them "not a shot". All 12 detections without a
  release that were not near another detection were warm-up moves or rebounds:
  no real shot lost there. These shots are kept apart from the exam set
  (audit_shots.csv), because they were picked by looking at the result.
- **Full-run release check (blind):** 40 random released shots (20 per
  shooter) outside the exam and the audit, labeled blind. 4 of them turned out
  to be in the ball training set (the sample did not exclude it). On the other
  36: 36/36 within 2 frames (95% interval 90-100%), 18/18 per shooter, all
  within 1.4 frames. The 4 training shots were also within 2 frames. With the
  exam, 103/103 unseen shots. Two labels were typos (an extra or a missing
  digit); they were re-labeled from the video, not copied from the automatic
  result. From now on, check samples exclude training shots in code.
- **Renamed to Swish or Brick:** a commercial coaching service already uses
  "ShotLab". Renamed before links and the README grew.
- **Analysis plan rewritten before labeling:** after two rounds of outside
  review and before any make/miss label existed. Features listed and frozen.
  Knee bend measured from before shot start, since shot start is a detector
  event and the dip comes earlier; feature 7 became knee-to-release time.
  Landmarks moved to an even time grid before smoothing, because frames drop.
  Wrist speed over 100 ms, smoothing fixed in time units so 30 and 60 fps
  measure the same thing. A4 uses absolute deviation with median and MAD within
  each shooter and session, a block-shuffle test, shot number and
  session-shooter terms. "Best range" got an exact procedure (5 bins chosen on
  training sessions, best bin vs the rest in the held-out session, one-sided,
  block shuffle, Holm). A1a uses within-session AUC and a shot-number baseline,
  because pooled AUC can rise from session differences alone. A3 compares
  shooters within sessions and is descriptive. Label checks: 10% with sound
  and 100 shots muted, since a relabel with sound cannot catch a wrong word
  said at recording time. "Can't tell" is checked as all makes and all misses.
  The A-B-B-A experiment is conditional, sized for ~9 points, with a
  manipulation check and block-level test.
- **Knee bend window:** checked before the freeze on 16 random shots per
  shooter, without labels. The deepest knee bend came about 0.15 s before shot
  start for Mehmet (range 0.06-0.31) and at or just after shot start for his
  father (range 0.0-0.16): he lifts the ball first, then bends. W = 1.0 s covers
  all of them. 4 of 32 had a bounce inside the window, so by the rule fixed
  before the check the feature uses the last local minimum before release
  (at least 5 degrees below the angle at release) instead of the smallest
  value. In all 4 the deepest bend was in the shot, not the bounce.
- **Plan completed before the freeze:** a final read found that the fatigue
  question and the leakage-cost analyses (random split, after-release
  information) had been agreed on but never written into the plan. Added as A6
  and M1-M3. Model settings fixed with no tuning; "not a shot" no longer breaks
  hot hand sequences; re-labels at least a day after first labels.

  ## Label corrections
2026-11-26. Corrections are added as new rows to make_miss_labels.csv; the
last row for a shot counts (read_labels). First labels stay in the file. In
S01 Mehmet, 3 rebound detections (audit_shots.csv) had taken the next shot's
outcome; corrected to not_a_shot. Clips now run 5 s after release (was 3 s:
the word often came later).
On 28 Nov an undo rewrote the file without those 3 first labels; restored from
commit ced8546, and undo now removes only the last raw row.
- **Label checks:** first labels finished on 5 Dec; both checks on 6 Dec, more
  than 24 hours later, on samples drawn in code before labeling (seed 0, 360
  earlier-used shots excluded). Check (a), 203 shots with sound, stratified by
  session and shooter: 203/203 agree. Check (b), 100 other shots (50 per
  shooter) with the sound off: 100/100 agree. No disagreements to review, no
  "can't tell" labels, 6 "not a shot". Upper 95% bound on the error rate:
  about 1.9% (a), 3.7% (b), 1.3% combined.
- **Missing knee features:** knee bend and knee-to-release are missing for 168
  shots (160 father's), because MediaPipe does not trust the father's right
  knee during the bend, most in S04. Checked from missing counts and
  visibility only, no labels. Filling the gap would invent the dip, and a
  lower visibility cut only for the knee would be a change made after seeing
  the data, so the primary analyses keep the plan's rule. A2a and A4 also run
  with the 5 non-knee features on all shots, to show whether leaving these
  shots out changes the answer. Recorded in the plan's Deviations.
- **Power with real numbers:** 1,012 shots for Mehmet (47.4% made), 1,015 for
  the father (56.7%). Smallest effect found 80% of the time, from the same
  normal approximation as the plan: best bin vs the rest 9.8 / 9.7 points
  (12.9 / 12.8 with Holm), hot hand 8.8 points for each, consistency 3.1
  points per 1 SD of mean |z| for both together. Close to the plan's guesses.
  The real tests (held-out sessions, block shuffles) are a bit more cautious,
  so these are lower bounds. Uses counts and make rates only, no features.
  These will be replaced by a simulation through the real A1a and A1b code
  (real features, made-up outcomes with a planted effect) once that code
  exists.
- **AUC in a session with one outcome:** AUC is undefined when every shot of a
  held-out session went in (or every one missed); such a session is left out
  of the weighted mean. Only likely for the father's S04 in A2a, where 5 shots
  have all 7 features.
- **Power simulation design (written before running it):** real table,
  features, sessions, shot numbers and missing values; real make/miss labels
  are not used. Made-up outcomes start from each shooter's real make rate in
  each session, so good and bad days stay as they were (uses make rates
  only, no features). The top fifth of each shooter's shots by elbow angle
  get +d points, the rest of that session are lowered so its make rate stays
  the same. d = 0 (1000 data sets) and 4, 8, 12, 16, 20 points (200 each).
  Cutoffs computed once from block shuffles of d = 0 data (a fixed-cutoff
  shortcut; shuffling every data set would take about 9 hours): A1a at the
  95th percentile from 5000 shuffles; A1b at the 95th and the 99.29th
  (Holm's strictest step, 0.05 / 7) from 20,000. Power is the share of data
  sets above the cutoff; the smallest effect is where it reaches 80%, by
  linear interpolation. d = 0 must give about 5%, as a check. Seed 0.
- **Power simulation, revised (9 Dec, before any real result):** the d = 0
  check failed: 26% instead of about 5%, for both shooters. A cutoff from
  shuffling one data set is too low: the chance link between features and
  blocks in that one set stays in every shuffle, so the shuffles show only
  part of the chance spread (one set's shuffles: mean -0.020, SD 0.024;
  fresh sets: mean -0.004, SD 0.031). The real test is not affected, because
  it compares the real data with its own shuffles. New design: cutoffs from
  fresh d = 0 data sets (A1a: 95th percentile of 2000; A1b: 95th and 99.29th
  of 20,000); power from 200 fresh sets per d as before. Added check of the
  real block test: 100 fresh d = 0 sets, each with its own 100 shuffles; the
  share with p <= 0.05 should be about 5%. Seed 0.
- **A1b tie rule detail:** when two best bins are equally close to the
  middle bin (2nd and 4th), the lower one is chosen. The plan says "closer to
  the median" and does not cover this case.
- **Power simulation results (9 Dec, before any real result):** both checks
  passed. Made-up data with no effect: A1a above its cutoff in 6.4% / 5.3%
  of sets (Mehmet / father), A1b in 6.2% / 6.8% (6.8% re-checked on 10,000
  more sets: 4.9%); the real block test gave p <= 0.05 in 5% / 4% (A1a) and
  3% / 6% (A1b) of 100 sets. Power for a +20 point top-fifth effect in one
  feature: A1a 20% / 27%; A1b 71% / 56% alone, 42% / 26% with Holm. 80% is
  not reached by 20 points in any test, so the smallest effect these tests
  find reliably is above 20 points. The formula's 10 points assumed the best
  bin is known in advance and that sessions do not differ; choosing the bin
  on training sessions and the spread of make rates and angles between
  sessions cost the rest. A null result therefore rules out only large
  single-feature range effects.
- **Shots-needed simulation design (written before running it):** A1b only,
  elbow, same made-up outcomes as the power simulation. Each session's real
  shots are repeated m = 1, 2, 4, 8 times (about 1,000 to 8,000 shots per
  shooter), with new made-up outcomes for every copy; copies keep their
  session, so a held-out session leaves with all its copies and no feature
  value leaks into training. Meaning: the same 8 days with m times more shots
  each; more days would add variety between sessions, so this is an
  approximation. For each m: cutoffs (95th and 99.29th percentile) from 5000
  fresh d = 0 sets; power at d = 5, 10, 15, 20 points from 200 sets each.
  Reported: shots per shooter at which power reaches 80% for 10 and for 20
  points, alone and with Holm. Seed 0.
- **Shots-needed results:** power reaches 80% for a +20 point top-fifth
  elbow effect at about 1,300 shots (Mehmet) and 1,800 (father); with Holm
  over 7 features, 2,500 and 3,300. For +10 points: about 5,000 and 6,700;
  with Holm 8,000 for Mehmet and not reached by 8,000 for the father. With
  about 1,000 shots each, only effects near 20 points or more are within
  reach.
- **Intervals for A1 and A2 (decided before any real result):** the plan
  asks for 95% intervals but does not say how for A1. A1a: the held-out
  predictions are kept fixed and 20-shot blocks are resampled with
  replacement within each session, 2000 times; the interval is the 2.5th to
  97.5th percentile of AUC(mechanics) - AUC(baseline). A1b: same, with each
  shot's in-bin flag kept fixed. Seed 0.
- **A4 details (decided before any A4 result):** Mahalanobis distance needs a
  robust covariance of 7 features per shooter-session; a shooter-session with
  fewer than 20 complete shots gets no distance (only the father's S04, 4
  complete shots). Effect per 1 SD: average marginal effect, coefficient x
  mean p(1 - p) x SD of the measure, from an unpenalized logistic regression
  (C = inf) with standardized shot number and one term per session and
  shooter. Every secondary measure gets its own two-sided block-shuffle test
  (10,000), not corrected, and is labeled secondary. 30 / 60 fps: effect and
  interval only. Direction (exploratory): coefficients of z and z^2 per
  feature, no test.
- **A5 details (decided before any A5 result):** the shuffle distribution is
  not centered on 0 (the streak selection bias), so the two-sided p is twice
  the smaller tail, and the shuffle mean is reported as the bias. Intervals:
  pairs resampled in 20-shot blocks within each session. The father's S05
  break: the last shot before it and the first after it form a hot-hand pair
  (same session, as the plan says), but not a rhythm pair (no wait time
  across videos). Rhythm: unpenalized logistic regressions; each measure gets
  a block-shuffle p and an interval.
- **A6 details and an exploratory addition (before any A6 result):** trend
  effect reported as points per 100 shots (average marginal effect of an
  unpenalized logistic regression with one term per session); interval from
  20-shot block resampling. Feature shifts: last minus first quarter of each
  session, averaged over sessions, interval from resampling sessions.
  Exploratory, added after seeing A5 (Mehmet's shuffle mean was positive,
  the father's was not): do 20-shot blocks differ in make rate more than
  chance? Statistic: shot-weighted squared distance of each block's make
  rate from its session's; one-sided p from shuffling make/miss within each
  session (10,000). Not in the plan and suggested by the data, so it can
  only be a lead for later work, never a finding.
- **M1 and M2 details (before running them):** M1 uses both models of A1a
  (logistic and the random forest) with a random 5-fold split of each
  shooter's shots (seed 0), pooled AUC, next to the held-out-session pooled
  AUC. M2: launch angle = angle of the line from the first to the third
  confident ball position after release, in pixels, positive upward and
  toward the basket. The 80% condition was checked on ball data only: 100% of
  shots (median 54 degrees). M2 adds it as an 8th feature to A1a with held-out
  sessions and reports the same within-session AUC gain and pooled AUC. No
  tests: these show a cost, not a finding.
- **Reliability details (measured without labels):** still stance = 0.5 to
  2.5 s of each recording (the first and last half second of the 3 s stance
  left out), through the same grid and smoothing as the features; jitter =
  SD of each angle, wrist speed = median over 100 ms steps; the wrist's range
  in torso lengths is reported to confirm the person stood still. Timing:
  every feature recomputed with the release 1 frame earlier and 1 frame
  later; change = mean of the two absolute changes, median over real shots;
  spread = median over shooter-sessions of the robust SD (1.4826 x MAD);
  reported per fps with their ratio. Camera check: median left-right
  shoulder distance over torso length in the still stance, per recording.