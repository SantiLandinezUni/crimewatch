<!--
Draft v2, Hamza, 18 Nov 2026. Rewritten against the repo as merged on main.
v1 assumed four model families; we have one (frame-level CNN, two backbones, two ablations).
Numbers from results/cnn_resnet18_binary/metrics.json, results/cnn_efficientnet_b0_binary/metrics.json,
the two val_summary.json ablations, and docs/data_section.md.
-->

# CrimeWatch — Slides outline

Owner: Hamza Almadi · Rubric criterion 8 (Presentation, 1.0 pt)

**10 minutes presenting + 2 minutes Q&A.** Slides are submitted with the deliverables on
24 Nov, so they are finished before the presentation, not after.

12 slides in 10 minutes averages 50 seconds. The timings below are uneven on purpose:
the demo and the results get more, the setup gets less. Total is 9:40, leaving 20
seconds of slack. **Rehearse against a clock** — running over is the commonest way to
lose presentation marks.

**Rule for every slide:** one idea, a visual, as few words as possible. The slide is not
the script. Numbers go on the slide only where the audience needs to read them.

---

## The story

Problem → who hurts → what we built → does it work → see it → what we got wrong → next.

The spine is slide 3: the operator's problem is **attention, not judgment**, so the
product is **triage, not detection**. If the audience remembers one sentence, that's it.

---

## Slide-by-slide

### 1 · Title — 15s · Hamza
Name, one-line pitch, six names, course and professor.
**Visual:** project name over a pixelated CCTV frame.
**Notes:** Don't read the names. "We tell a shopping-centre operator which four minutes
of footage to watch out of twelve hours."

### 2 · The operator problem — 50s · Hamza
**Visual:** a wall of feeds, one highlighted. No bullets.
**On slide:** ~50 % of target behaviours detected (Donald et al. 2015).
**Notes:** 42 professional operators, 90-minute video, staged thefts, one camera, lab
conditions — they caught about half. A real control room is worse. Say we dropped the
industry's famous "95 % after 22 minutes" statistic because we traced it and couldn't
verify it. That one sentence buys credibility for every number that follows.

### 3 · Triage, not detection — 40s · Hamza
The pivot. The operator doesn't need a machine that decides; they need a queue.
**Visual:** twelve hours of timeline collapsing into four ranked clips.
**Notes:** This is why the product is a review queue and not an alarm, and it sets up the
Responsible AI position: a human decides, every time.

### 4 · Market and business model — 50s · Hamza
**Visual:** three figures, nothing else.
**On slide:** 592 Spanish centres · €58.5 bn sales (AECC 2025) · annual licence per site,
€4,500–15,000.
**Notes:** Give the bottom-up number — about €5.3 m a year if we took every Spanish
centre. **Say it's small and say why we'd still start there.** Don't quote the global
$37.8 bn forecast as if we'd capture a slice.

### 5 · The data — 50s · Carla
**Visual:** `eda_train_videos_per_class.png`.
**On slide:** 1,900 videos · 127.5 hours · 950 crime / 950 normal · 290 test.
**Notes:** YouTube and LiveLeak, multilingual search, ten annotators, official split kept,
counts match the paper's Table 2 exactly. **Don't call it US footage** — the paper never
says where it was filmed.

### 6 · What's wrong with the data — 60s · Carla
The honesty slide, and the strongest in the deck.
**Visual:** `eda_crime_coverage_hist.png`.
**On slide:** median crime video is **14 % crime** · all videos **320×240** · image
properties alone reach **AUC 0.698**.
**Notes:** Three things. The labels are weak — the median crime video is 86 % normal
footage. Every video is quarter-VGA against modern 1080p cameras. And crime videos are
systematically *different footage*: less sharp, five times more often black and white, so
brightness and sharpness alone separate crime from normal at 0.698 with no content at
all. **That 0.698 is the number the model has to beat to have learned anything.** This
slide is why our results are honest rather than impressive.

### 7 · Method — 60s · Fede (protocol) + Massimo (model)
**Visual:** the pipeline diagram — clip → 2 fps frames → 224×224 → features → 8-second
segments → model → segment scores → video score.
**Notes, Fede (25s):** validation is 15 % of official train, stratified, split by whole
video, seed 42; test touched once per model after the threshold is fixed on validation;
bootstrap CIs because 290 videos is small.
**Notes, Massimo (35s):** frame-level CNN, ImageNet-pretrained, head trained first on a
frozen backbone then the last blocks unfrozen at a lower learning rate, BCEWithLogitsLoss
with pos_weight, AdamW. Video score = mean of frame scores, chosen on validation.
**Don't explain architectures here** — that's Q&A. Say why each choice exists.

### 8 · Results — 70s · Massimo
**Visual:** AUC bar chart with 95 % CIs, including the 0.698 image-properties line.
**On slide:**

| | Test ROC-AUC [95 % CI] | Recall | Frame AUC |
|---|---|---|---|
| Image properties only | ~0.698 (val) | — | — |
| EfficientNet-B0 | 0.909 [0.875, 0.940] | 0.857 | 0.781 |
| **ResNet-18** | **0.943 [0.917, 0.966]** | **0.900** | 0.791 |

**Notes:** Lead with 0.943, then immediately give the interval and say the test set is
290 videos. Recall 0.900 means we catch 126 of 140 crime videos and raise 28 false alarms
on 150 normal ones. Explain the threshold as a **business decision**: recall over
precision, because a missed incident costs more than an extra clip in the queue. Two
ablations on validation: freezing the backbone costs about 1.2 points (0.917 vs 0.929),
and **augmentation changed nothing** (0.9291 vs 0.9292) — report it, don't hide it.

### 9 · Where it fails — 50s · Carla
**Visual:** two segment-timeline plots, one success and one failure, scores against the
true crime interval.
**On slide:** `[fill from error analysis]` — weakest classes by recall.
**Notes:** Name the classes we miss. Expect Shoplifting and Stealing to be weak and say
so: they are the noisiest labels, the thinnest classes (29 training videos for
Shoplifting) and the most commercially important, which is an uncomfortable combination
worth stating out loud. Say whether false positives concentrate on dark or
black-and-white footage — that tests the shortcut risk from slide 6.

### 10 · Demo — 80s · Santi
The longest slot and the one people remember.
**Visual:** live app if reliable, **recorded GIF if there's any doubt**. Decide at the
rehearsal and don't change it after.
**Notes:** Upload, ranked queue, click the top clip, timeline shows which 8 seconds,
keyframes appear pixelated. Say "every frame you're seeing has been pixelated by our
privacy function" while it's on screen — it lands better as a demo than as a claim.
**One thing to settle first:** the app ships EfficientNet-B0, but ResNet-18 is our best
test number. Either switch the app or say in one line why the demo uses the other
backbone. Don't let the deck contradict itself.
**Have a fallback.** A failed live demo costs 80 seconds and your composure.

### 11 · Responsible AI — 50s · Hamza
**Visual:** four short lines or icons. No paragraphs.
**Notes:** No biometric identification, no emotion recognition, so we sit outside the
Article 5 prohibitions. Blurring is enforced in code, not promised in a policy — and
irreversible blurring counts as erasure under EDPB guidance. **Say we considered sending
alerts to police and decided against it**, because it moves the system toward the
law-enforcement high-risk category and shifts the cost of a false positive onto a member
of the public. If time: triage is itself data minimisation — fewer innocent people get
watched by a human.

### 12 · Limitations and next steps — 45s · Hamza
Close on honesty, not a pitch.
**Visual:** two short columns, "what we don't know" and "what we'd do next".
**Notes:** One architecture family, so we can't say whether temporal models or MIL would
help. 290 test videos and a five-point confidence interval. Footage that looks nothing
like a Spanish mall. Next: a pilot measured on the centre's own incidents, temporal
annotations for training, more data for the weak classes. Finish with the sentence from
slide 3.

---

## Timing

| Slide | Seconds | Starts at | Presenter |
|---|---:|---:|---|
| 1 Title | 10 | 0:00 | Hamza |
| 2 Operator problem | 40 | 0:10 | Hamza |
| 3 Triage, not detection | 35 | 0:50 | Hamza |
| 4 Market and model | 40 | 1:25 | Hamza |
| 5 The data | 50 | 2:05 | Carla |
| 6 What's wrong with the data | 60 | 2:55 | Carla |
| 7 Method | 60 | 3:55 | Fede + Massimo |
| 8 Results | 70 | 4:55 | Massimo |
| 9 Where it fails | 50 | 6:05 | Carla |
| 10 Demo | 80 | 6:55 | Santi |
| 11 Responsible AI | 45 | 8:15 | Hamza |
| 12 Limitations and next steps | 40 | 9:00 | Hamza |
| **Total** | **580 s** | **ends 9:40** | |

**Rehearse against the "Starts at" column, not the per-slide seconds.** Put a stopwatch
where the speaker can see it. If the clock is ahead of the column when a slide opens, the
previous speaker ran long and the next one must take it back — do not let it compound to
slide 10, which is the slide worth the most.

An earlier version of this table listed the same per-slide times but stated a total of
9:40; the seconds actually summed to 10:20, which is over the slot. The fix was 40 seconds
cut from slides 1, 2, 3, 4, 11 and 12 — all of them Hamza's, so no other presenter's time
changed. The deck's speaker notes carry these times and the cumulative start.

## Two things the team must decide, not drift into

**1. Sofia has no slide, because `models/temporal.py` is still a stub.** Everyone else
has merged work: Fede built `splits.py` and `metrics.py`, Massimo the datasets and the
CNN, Carla privacy, viz, EDA and the error analysis, Santi the pipeline and the app.
The professor can adjust individual grades, and the contribution table is generated from
`git log`, so this will be visible whatever the deck says. Options, in order of
preference: Sofia gets the CNN-LSTM working in the next few days and takes a slot in 7
and 8; or she presents the evaluation protocol in slide 7 while Fede answers in Q&A; or
she takes slide 12. **Raise it directly rather than letting the deck decide it.**

**2. The app ships EfficientNet-B0; ResNet-18 is the better model.** Switch the app or
explain the gap on slide 10. Either is fine, but it has to be deliberate.

## Figures

| Slide | Figure | Status |
|---|---|---|
| 1, 10 | App screenshots — `app_ranking.png`, `app_clip_detail.png`, `app_sidebar_limitations.png` | **Done** (Santi) |
| 5 | `eda_train_videos_per_class.png` | **Done** (Carla) |
| 6 | `eda_crime_coverage_hist.png`, `eda_black_white_by_class.png` | **Done** (Carla) |
| 7 | Pipeline diagram | **Missing — unassigned** |
| 8 | AUC bar chart with CIs and the 0.698 line | **Missing** — needs making from `metrics.json` |
| 9 | Two segment-timeline plots | Needs the error analysis merged |

Every figure needs a title, axis labels and a font size readable **from the back of a
room**. A chart that works in a report is usually too small on a projector.

## Before the presentation

- [ ] Assign the pipeline diagram and the AUC bar chart. Both are missing and neither
      has an owner.
- [ ] Fill slide 9 from the error analysis once `carla/error-analysis` is merged.
- [ ] Settle the Sofia question and the EfficientNet/ResNet-18 question.
- [ ] Decide live demo versus recorded, and build the fallback either way.
- [ ] Full rehearsal against a clock. If it runs over 10:00, cut from slides 2 and 4.
- [ ] Everyone reads their own section of `docs/qa_prep.md`.
- [ ] Export to PDF and submit with the deliverables on 24 Nov.
