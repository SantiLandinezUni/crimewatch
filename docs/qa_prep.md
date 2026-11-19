<!--
Draft v2, Hamza, 18 Nov 2026. Rewritten against the repo as merged on main.
v1 prepared people for a baseline, a CNN-LSTM and MIL. Those do not exist, so the
sections for Fede and Sofia now cover what they actually built.
Numbers from results/*/metrics.json and docs/data_section.md.
-->

# CrimeWatch — Q&A preparation

Owner: Hamza Almadi · One section per person

Two minutes of Q&A, and **the professor can adjust individual grades based on it.**
The team rule is that everyone can explain every line of their own code.

**Three rules for every answer:**

1. **Answer in two or three sentences, then stop.** Over-explaining reads as covering.
2. **"We didn't test that" is a complete answer.** Guessing is what loses marks. The
   follow-up is always "here's how we'd find out."
3. **Never state a number you haven't checked.** If unsure, say it's in the report and
   you don't want to misquote it.

---

## Everyone should be able to answer these

**"What is the main task?"**
Binary video classification: does this clip contain a crime. We score 8-second segments
and take the video score from them, which is what lets the product rank clips for review.

**"Why UCF-Crime?"**
The standard public benchmark for real-world surveillance anomaly detection: 1,900
untrimmed CCTV videos, 127.5 hours, 13 crime types plus normal, with temporal
annotations on the test set so we can evaluate *where* a model fires, not just whether.
We used the official release and kept the authors' train/test split; our counts match
Table 2 of the paper exactly.

**"How did you avoid data leakage?"**
Validation is 15 % of the official training set, stratified by class, split by whole
video with seed 42. No video appears in two splits. The test set is touched once per
model, after the threshold has been fixed on validation. Thresholds, early stopping and
model selection all come from validation only.

**"What's the headline result?"**
ResNet-18 frame CNN: test ROC-AUC **0.943, 95 % CI [0.917, 0.966]**, recall on crime
**0.900** at our operating point — 126 of 140 crime videos caught, 28 false alarms out of
150 normal videos. Frame-level AUC 0.791.

**"What would you do differently?"**
Pick one honest answer. Good options: run the frozen-feature baseline we planned so the
comparison table has a proper reference point; get the temporal model working; start the
error analysis earlier.

---

## Hamza — business, Responsible AI, report

**"Where does that market number come from?"**
Three sources, all dated. Video analytics $12.7 bn in 2024 to $37.8 bn by 2030 at 19.5 %
CAGR, Grand View Research. European retail crime about €21.3 bn with average shrinkage
1.44 %, Centre for Retail Research — but that's 2018–19 data and I flag it as an order of
magnitude. The Spanish estate is 592 centres with €58.5 bn of sales in 2025, from AECC.

**"Veesion raised €38 m doing this. Why would anyone buy yours?"**
They're the proof the problem is real. But they solve a different one: gesture-based
shoplifting detection inside a store, alerting staff live. We detect events across a
centre and produce a ranked review queue with a timeline showing where to look. Theirs is
interception, ours is triage, and the user differs — store staff versus a control-room
operator with sixty feeds.

**"Does it reduce theft?"**
We don't claim that. No deployment, no control group, 290 test videos. Any
theft-reduction figure would be invented. We claim reviewed minutes per incident found,
which a pilot can measure against a baseline week.

**"What's original here? It's a public dataset and pretrained models."**
Reframing an academic benchmark for a named commercial user; ranked review rather than
live alerts; face blurring as a hard code dependency rather than a policy promise;
frame-level evaluation so we report *where* the model fires; and an honest account of a
shortcut in the data that most papers on this benchmark don't check. The models and data
are standard and cited.

**"Is this high-risk under the EU AI Act?"**
As built, we argue no. No biometric identification, no emotion recognition, no biometric
categorisation, and we never assess whether a *person* will offend — we score footage.
Article 6(3) also exempts systems performing a preparatory task or detecting patterns
without replacing a human assessment, which is what a review queue is. Two caveats I'd
give unprompted: the exemption never covers profiling of natural persons, and "without
influencing" depends on operators not deferring to the queue in practice.

**"Your proposal said you'd alert the police."**
We considered it and decided against it. It moves the system toward the Annex III
law-enforcement domain, weakens the preparatory-task argument, and shifts the cost of a
false positive onto a member of the public.

**"Is the footage GDPR special-category data?"**
Not as we process it. Under EDPB Guidelines 3/2019, video becomes Article 9 biometric
data only when technically processed to uniquely identify someone. We never do that and
store no templates, so it stays ordinary personal data under the centre's existing basis.

---

## Fede — splits, metrics, evaluation protocol

*You built `splits.py` and `metrics.py` — the evaluation infrastructure every result in
this report runs through. That is criterion 5. Own it.*

**"Why ROC-AUC as the primary metric?"**
It's threshold-independent, so it measures ranking quality rather than one operating
point, and ranking is what the product does. We report PR-AUC alongside it because
deployment would be far more imbalanced than our balanced test set.

**"Why bootstrap confidence intervals?"**
290 test videos is small. A point estimate implies precision we don't have. We resample
1,000 times with seed 42 and report 95 % intervals — ours is [0.917, 0.966], about five
points wide, which is why we don't over-claim small differences between models.

**"How did you choose the threshold?"**
On validation only, never on test. We compare a max-F1 point and a recall ≥ 0.9 point.
The product argument favours recall: a missed incident costs more than an extra clip.

**"What is frame-level AUC and why report it?"**
Video-level AUC says whether we flagged the right video; frame-level says whether we
flagged the right *moment*, by expanding segment scores to frames and comparing against
the temporal annotations. A model can get the video right for the wrong reason, and the
timeline in our product depends on getting the moment right. Ours is 0.791 against 0.943
video-level — the gap is the honest part.

**"Why is your validation split by video rather than by frame?"**
Because frames from one video are near-duplicates. Splitting by frame would put almost
identical images in train and validation, and the score would be meaningless. Splitting
by whole video is the only way the validation number means anything.

**"Why didn't you build the baseline you planned?"**
Say it plainly: we ran out of time, and it's listed in the report as a limitation. The
consequence is that our comparison rests on one architecture family. The nearest thing we
have to a reference point is Carla's image-properties model at AUC 0.698, which our CNN
clearly beats at 0.943.

**Be ready for:** 73.8 % of training segments come from normal videos even though videos
are balanced 50/50, and the longest 1 % of videos supply 31.1 % of all segments.

---

## Massimo — datasets, frame-level CNN

*The model in this report is yours. Expect the most technical questions.*

**"Why ResNet-18 and EfficientNet-B0?"**
Both are ImageNet-pretrained and small enough to train on the hardware we had. Running
two backbones gives a sanity check that the result isn't an artefact of one architecture
— and it turned out to matter, since they disagree between validation and test.

**"Justify your augmentations."**
RandomResizedCrop and horizontal flip because framing and left-right orientation are
arbitrary. ColorJitter because CCTV lighting varies through the day. **No vertical flips**
— surveillance footage is never upside down, so it would teach something that never
happens. Honest result: in our ablation, augmentation made essentially no difference on
validation, 0.9291 against 0.9292.

**"Why BCEWithLogitsLoss with pos_weight?"**
Binary task; `pos_weight` lets us raise the cost of missing a crime, matching the
product's preference for recall. `BCEWithLogitsLoss` folds the sigmoid in, which is more
numerically stable than sigmoid plus BCE.

**"Every frame of a crime video is labelled 1, even the boring ones. Isn't that broken?"**
Yes, and it's the central difficulty. The median crime video is only 14 % crime by
duration, so most frames carry the wrong label. We handle it by aggregating frame scores
to a video score — mean, max and top-3 mean, chosen on validation, where mean won. MIL is
the principled version of the same idea and we didn't get to it.

**"Why freeze then unfreeze?"**
A randomly initialised head sends large gradients backwards and would damage the
pretrained features. We train the head on a frozen backbone for three epochs, then
unfreeze at a lower learning rate. The ablation says this is worth about 1.2 AUC points
on validation: 0.917 frozen versus 0.929 fine-tuned.

**"Your two backbones disagree. Which is better?"**
EfficientNet-B0 wins on validation (0.943 vs 0.929), ResNet-18 wins on test (0.943 vs
0.909). With 290 test videos and overlapping confidence intervals, the honest answer is
that we can't tell, and that's what the report says.

**"How do you know it isn't just reading the image quality?"**
Good question, and we checked. Image properties alone reach AUC 0.698 on the training
split. Our model reaches 0.943, so it has learned something beyond the camera — but 0.698
is the floor, not zero, and the error analysis checks whether false positives concentrate
on dark and black-and-white footage.

---

## Sofia — temporal models

*As of now `models/temporal.py` is a stub and there is no temporal result. Two honest
routes: get the CNN-LSTM running before the 24th, or be ready to answer for the design
you specified without claiming a result.*

**"What did you work on?"**
Answer honestly and specifically. Do not imply a result exists.

**"Why should temporal modelling beat single frames?"**
A crime is a sequence, not a picture. A raised arm is ambiguous in one frame and clear
across two seconds. Frame models throw the order away; a recurrent model over segment
features reads it.

**"How would you have built it?"**
A bidirectional LSTM over the cached ResNet-18 features, one logit per 8-second segment,
with the video logit as a top-k mean of segment logits. Top-k rather than mean because a
mean dilutes a short crime in a long video — and our median crime video is only 14 %
crime, so that dilution is the whole problem.

**"Why cached features rather than end-to-end video?"**
Compute. Features for all 1,900 videos are about a gigabyte, so it trains on a laptop
instead of a GPU-day, and it keeps the comparison fair because every model sees the same
features.

**"Why didn't it get done?"**
Say what happened, briefly, without blaming anyone. Then say what it would have told us:
whether motion over time adds anything over single frames on this data, which is now an
open question in our limitations rather than a finding.

---

## Carla — privacy, EDA, error analysis

*Your EDA produced the most interesting finding in the project. Lead with it.*

**"What did the EDA tell you?"**
Three things. The labels are weak — the median crime video is only 14 % crime by
duration, and 51 % of events last one 8-second segment or less. The data is uniform and
dated — every video is 320×240. And there's a shortcut: crime videos are systematically
different footage, less sharp and five times more often black and white, so image
properties alone separate crime from normal at **AUC 0.698 ± 0.033** with no content at
all.

**"Why does the 0.698 matter?"**
Because it's the floor. A model scoring near 0.70 may be reading the camera, not the
crime. It turns an abstract worry about spurious correlation into a number our models
have to beat, and ours does, at 0.943.

**"How does the face blurring work, and does it fail?"**
OpenCV YuNet detects faces and we pixelate each box enlarged by a margin, with a Haar
cascade fallback. It does fail — CCTV faces are often too small to detect. That's why
strict mode pixelates the whole frame when the short side is under 480 pixels, which is
every frame in this dataset at 320×240. Detection is used **only** to blur, never to
recognise.

**"Isn't face detection a form of biometric processing?"**
Detection is not identification. We find that a face is present; we never compute a
template, compare it to anything, or link it across frames. Under EDPB Guidelines 3/2019
that keeps it outside Article 9, which turns on processing for the purpose of uniquely
identifying someone.

**"Which errors matter most?"**
False negatives on subtle classes. Shoplifting is the most commercially important class,
has only 29 training videos, median crime coverage of 10.7 %, and independent annotators
re-label 30 % or more of those videos as Normal. Expect it to be weak and say so.

**`[fill from the error analysis]`** — per-class recall, and whether false positives
concentrate on dark, crowded or low-quality footage.

---

## Santi — pipeline, prototype, repo

**"Why 2 fps and 224×224?"**
224 is what the ImageNet-pretrained backbones expect. 2 fps because crimes here unfold
over seconds — the median event is 8 seconds — so 30 fps mostly adds near-identical
frames at fifteen times the storage and compute.

**"Why cache features instead of training end-to-end?"**
Compute once, reuse everywhere. About a gigabyte for all 1,900 videos, so teammates train
on laptops instead of queueing for the cluster, and every model sees identical inputs.

**"Walk me through the prototype."**
Upload clips, we extract frames and features, the model scores 8-second segments, the app
ranks clips by video score and draws a timeline per clip so the operator sees which 8
seconds to watch. Keyframes are pixelated. The threshold slider defaults to the
validation-chosen value.

**"Why is the video score the maximum over segments?"**
One suspicious segment is enough to warrant review. It suits triage, where a missed
incident costs more than an extra check. The trade-off is that long videos get more
chances to produce a false alarm — and our longest 1 % of videos supply 31 % of all
segments, so that matters.

**"Is it reproducible?"**
Fresh clone, conda env, `pip install -e .`, `pytest -q`. Every notebook restarted and run
top to bottom before submission. All paths from `config.py`, seed 42 everywhere, no data
or environments in the repo, and the EfficientNet checkpoint is committed so the app runs
from a fresh clone.

**"Why does the app use EfficientNet-B0 when ResNet-18 scores better?"**
Have an answer ready before the day. Either switch the default, or say it was the model
available when the app was wired up and the difference is within the confidence interval.

---

## Questions nobody wants and everyone should prepare

**"Which part of this did an AI write?"**
Answer honestly and specifically — it's in the declaration, and evasiveness is worse than
the fact. Name what you used it for, what you verified, then demonstrate it by explaining
your code.

**"You planned four models and built one. What happened?"**
The straight answer: we built the data pipeline, the evaluation module, the frame CNN and
the prototype, and ran out of time for the baseline, the temporal model and MIL. They're
listed as limitations, not as results. Don't invent a reason.

**"This wouldn't work in a Spanish shopping centre."**
Agreed, and the report says so. Quarter-VGA training footage, a class mix where the
largest crime category is road accidents, undocumented demographics, and a measurable
shortcut in image quality. The only honest way to find out is a pilot on the centre's own
incidents.

**"Your confidence intervals overlap. Do you actually have a best model?"**
No, and we say so. ResNet-18 is better on test and worse on validation; the intervals
overlap. With 290 test videos we can say the approach works, not which backbone wins.
