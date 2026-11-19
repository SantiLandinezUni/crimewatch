<!--
Assembled by Hamza, 18 Nov 2026, from docs/*.md and results/*/metrics.json.
Ready to paste into the Google Doc. Page budget per docs/report_outline.md; target 13-14 of the
allowed 10-15 pages.

STATUS OF EACH SECTION
  1  Executive summary      DRAFT by Hamza — rewrite once results are final
  2  Problem and business   FINAL (Hamza)
  3  Data                   FINAL (Carla), lightly trimmed from docs/data_section.md
  4  Methodology            DRAFT by Hamza from config.json, splits.py, metrics.py and train_cnn.py
                            ** Fede and Massimo must verify and expand their parts **
  5  Experiments            FINAL numbers; error analysis [PENDING Carla]
  6  Prototype              FINAL (Santi), trimmed from docs/section_prototype.md
  7  Responsible AI         FINAL (Hamza), condensed from docs/responsible_ai.md
  8  Conclusions            DRAFT by Hamza
  9  Contribution table     Each member to confirm their own row
 10  AI-use declaration     TEMPLATE — we fill this in together
-->

# CrimeWatch: Flagging Crime Events in CCTV Video

**IE University — AI: Machine Learning & Analytics — Prof. Paula Delgado-Santos**

Santiago Landínez · Federico Mendez · Massimo Vitale · Sofia Paparo · Carla Palmes · Hamza Almadi

---

## 1. Executive summary

A shopping-centre control room has more camera feeds than any operator can watch. The
best evidence available says professional CCTV operators detect roughly half of the
behaviours they are looking for, under laboratory conditions with a single camera. The
constraint is attention, not judgment — which makes this a triage problem rather than a
detection problem.

CrimeWatch ranks recorded clips by the probability that they contain a crime and shows
the operator which eight seconds of each clip to watch. We trained frame-level
convolutional networks on UCF-Crime, 1,900 real surveillance videos covering 13 crime
types, and evaluated them on the official 290-video test split under a protocol that
touches the test set once per model.

Our selected model is a fine-tuned **EfficientNet-B0**, chosen on validation AUC (0.943)
before the test split was touched. On test it reaches a ROC-AUC of **0.909 (95 % CI
0.875–0.940)** and catches **120 of 140 crime videos** at an operating point also fixed on
validation, raising 27 false alarms across 150 normal videos. ResNet-18 scores higher on
test (0.943) and lower on validation (0.929); we report that comparison in Section 5 but
do not promote it, because selecting the model on the test split is the specific error our
protocol exists to prevent. A logistic regression on image properties alone — brightness,
sharpness, colour, no content — reaches 0.698 on the same data, so the gap between 0.698
and 0.909 is our evidence that the network learned something about events rather than
about cameras. A working Streamlit prototype
demonstrates the ranked-review workflow with every displayed frame pixelated.

The main limitation is breadth: we completed one architecture family, so we cannot say
whether temporal modelling or weak-label learning would do better. The test set is small
enough that a five-point confidence interval is the honest unit of comparison.

---

## 2. Problem, users and business value

### 2.1 The operator problem

A shopping centre runs a control room with more camera feeds than any person can watch.
The operator is not asked to be a better classifier than a machine; they are asked to
divide fixed attention across a growing number of screens for an entire shift.

Donald, Donald and Thatcher (2015) measured this directly: 42 full-time CCTV operators
and 31 novices watched a 90-minute single-camera video containing staged theft-related
behaviours. Across the sample, operators detected **about half** of the target
behaviours, with a high false-alarm rate. Specialists held their performance through the
first hour; generalists degraded.

Two things follow. Half of what matters is missed even under laboratory conditions, with
one camera and a participant who knows they are being tested. And experience matters more
than effort, but staffing specialists on every screen is not economic.

That makes this a **triage problem**. The operator does not need a system that decides
whether a crime occurred. They need the twelve minutes worth watching out of the twelve
hours that exist, ranked, with a reason attached. A human still makes every call.

*A widely repeated industry statistic claims operators miss 95 % of activity after 22
minutes. We traced it to secondary citations of a 1999 US National Institute of Justice
guide and could not verify it in the original, so we do not use it.*

### 2.2 Who the user is

The **end user** is a security operator in a shopping-centre control room, working shifts,
monitoring many feeds and handling incident review. The **buyer** is the centre manager or
the contracted security provider, who purchases on cost per incident handled and on
liability rather than on model accuracy. The **data protection officer** is a necessary
approver for anything touching camera data.

We deliberately exclude law enforcement as a user. Routing automated alerts to police
changes the regulatory position of the system and transfers the cost of a false positive
onto a member of the public (Section 7.1).

### 2.3 Market

European retail crime cost almost **$26 bn (€21.3 bn)** per year, around **$76.90 per
head**, with average shrinkage of **1.44 %**, across a survey of 328 retailers operating
roughly 48,000 stores in eight countries including Spain (Centre for Retail Research,
2018–19 data). We cite this as an order of magnitude rather than a current figure.

The global video analytics market was **USD 12.7 bn in 2024**, projected to reach
**USD 37.8 bn by 2030** at a 19.5 % CAGR (Grand View Research).

Our beachhead is the Spanish shopping-centre estate: **592 centres and retail parks**,
**€58.5 bn in sales** and **1,955 million visits** in 2025 (Asociación Española de Centros
y Parques Comerciales). It is a countable market — every prospect in Spain can be named.

### 2.4 Competitive landscape and what is ours

Incumbent video-management vendors (Genetec, Milestone, Avigilon, BriefCam) sell analytics
as modules on systems a centre already owns; Genetec publishes SaaS rates of $149–199 per
camera per year. The closest AI-native competitor is **Veesion** (Paris), which detects
shoplifting gestures on existing store cameras and alerts staff live: €38 m Series B in
May 2025, over 5,000 stores in 25 countries. Their existence is the strongest available
evidence that the problem is real and that buyers pay to solve it.

| | Incumbent VMS analytics | Veesion-style gesture AI | **CrimeWatch** |
|---|---|---|---|
| Primary user | Integrator / IT | Store staff | Control-room operator |
| Scope | Rules and object detection | Shoplifting gestures in-store | 13 crime event types + normal |
| Interaction | Live alerts | Live push alerts | **Ranked review queue** with per-segment timeline |
| Privacy posture | Often includes recognition modules | Gesture-based | **Blurring enforced in code**; no identification |
| Evidence | Vendor-stated | Vendor-stated | **Published video- and frame-level AUC with 95 % CIs** |

**What we claim as original.** Five things. We reframe an academic benchmark as a review-
triage tool for a named commercial user. The output is a ranked queue with a timeline
showing *where* to look, built for the attention problem in 2.1 rather than for real-time
interception. Face blurring is a hard dependency of any code path that renders a frame,
including our own figures, rather than a policy commitment. We evaluate at frame level
against the temporal annotations, so we report where a model fires and not only whether.
And we test and report a shortcut in the data — that image quality alone predicts the
label at AUC 0.698 — which most published work on this benchmark does not check.

### 2.5 Business model

An **annual licence per site**, tiered by camera count, sold as an overlay on the centre's
existing cameras and video-management system. No hardware, no per-incident pricing.

| Tier | Cameras | Licence / year |
|---|---|---|
| Small centre | under 60 | €4,500 |
| Mid centre | 60–150 | €9,000 |
| Large centre | over 150 | €15,000 |

This is a pricing hypothesis, benchmarked against the one published competitor rate we
could find rather than validated with customers. At €60–150 per camera per year it sits
below the cost of the video-management system it augments.

Sizing it honestly from the bottom up: 592 Spanish centres at an average €9,000 is
**about €5.3 m a year at complete market capture**. That is small, and we state it rather
than quoting the global forecast and implying we would take a slice of it. Spanish
shopping centres are a proving ground; the expansion path is retail chains, then transport
and logistics, then other European markets under the same regulatory frame.

A security guard costs €20,781 gross per year under the 2026 collective agreement, so a
€9,000 licence is under half a guard-year. The defensible claim is not replacing a guard —
we have no evidence for that, and it is the wrong pitch to a provider whose business is
staffing. It is that the same team covers more cameras and spends less of the shift
scrubbing footage.

**Cost to serve, estimated.** A licence is only a business if inference is cheap, so we
size it rather than assume it. The model scores 2 frames per second per camera at
224×224. Taking a conservative 500 frames per second of sustained ResNet-18 inference on
one mid-range cloud GPU, that GPU covers roughly 250 cameras — about two sites of our
assumed size. At a list rate near €0.35 per GPU-hour, continuous operation is about
€3,000 per GPU-year, or **€1,200–1,500 per site per year** once storage and headroom are
included. Against a €9,000 licence that is a gross margin in the mid-80s, and it stays
positive even if our throughput estimate is wrong by a factor of three. The caveat
matters: this is arithmetic from published hardware rates, not a benchmark we ran, and
the sensitive variable is camera count per site — the one number we could not source.

**We do not claim CrimeWatch reduces theft.** We have no deployment, no control group and
a 290-video test set. A three-month pilot with one centre group would measure the claim we
do make: minutes of footage reviewed per incident found, recall on crime, false alarms per
camera per day, and time to locate the relevant segment.

---

## 3. Data

### 3.1 Source

**UCF-Crime** (Sultani, Chen & Shah, 2018): 1,900 untrimmed real-world surveillance
videos, 950 showing one of 13 crimes and 950 normal, **127.5 hours** in total. The authors
collected them from YouTube and LiveLeak using text queries in several languages, with ten
trained annotators discarding edited, pranked, news and non-CCTV footage. We downloaded
the official release and kept the authors' train/test split; our counts match Table 2 of
the paper exactly for every class and both splits. The data is for research use only and
is never committed or shared outside the team.

Labels exist at two levels. **Training videos carry only a video-level label** — this
video contains a robbery — without saying when. **Test crime videos also carry temporal
annotations**: the start and end frame of each event (156 events across 140 videos).

### 3.2 Splits and class balance

| | Train | Validation | Test |
|---|---|---|---|
| Videos | 1,368 | 242 | 290 |

Validation is 15 % of the official training videos, stratified by class and split by whole
video (seed 42); its class mix differs from training by at most 0.3 percentage points.

The **binary task is balanced by design**, which is not realistic: in a real centre crime
is a tiny fraction of footage, so most alarms would be false even for a good model. The
**14-class task is imbalanced**, from 27 training videos (Shooting) to 145 (Robbery), and
the test mix differs from training — Shooting is 1.7 % of training but 7.9 % of test.
Seven crime classes have five or fewer test videos, so their per-class scores are only
indicative.

*Figure 3.1 — videos per class (`eda_train_videos_per_class.png`).
Figure 3.2 — class share, train vs test (`eda_class_share_train_vs_test.png`).*

### 3.3 Video properties

**All 1,900 videos are 320×240**, and 1,889 run at 30 fps. Lengths range from 3.5 seconds
to about nine hours. The typical crime and normal video are the same length (median 70.9 s
vs 72.0 s), but a few very long normal videos lift the normal mean to 355 s against 128 s
for crime.

This matters because models score 8-second segments: although videos are balanced 50/50,
**73.8 % of training segments come from normal videos**, and the 19 longest videos — 1 % of
the dataset — supply **31.1 % of all segments**. Training therefore needs per-video
sampling, and because a video's score is the maximum over its segments, long normal videos
get more chances to produce a false alarm.

*Figure 3.3 — video length by class (`eda_video_length_by_class.png`).*

### 3.4 The weak-label problem

Crimes are short. The median annotated event lasts **8.0 seconds**, and 51 % of events fit
within a single 8-second segment. Measuring what share of each test crime video actually
shows the crime: the median is **14 %**, and in 71 % of crime videos it is under a quarter.
If every segment of a crime video were labelled "crime", about three labels in four would
be wrong.

Shoplifting — the most relevant crime for our users — is among the most diluted classes
(median coverage 10.7 %, median event 5.7 s) and has only 29 training videos.

*Figure 3.4 — crime coverage per video (`eda_crime_coverage_hist.png`).*

### 3.5 Lighting, image quality and a shortcut risk

On 16 sampled frames per video we measured brightness, contrast, sharpness (variance of
the Laplacian) and colourfulness. Crime videos are **less sharp** (median 1,236 vs 1,755)
and **five times more often black and white** (13.2 % vs 2.6 %), concentrated in
night-time classes: Stealing 36 %, Arson 28 %, Burglary 24 %.

These camera properties cannot see a crime, yet on the training split they separate crime
from normal with **AUC 0.698 ± 0.033** (logistic regression, 5-fold cross-validation). A
t-SNE map of mean ResNet-18 video features shows the same structure: black-and-white
videos form their own group, where most Arson and Stealing videos sit.

Part of what any model learns on this dataset may therefore be the camera, not the crime.
We treat **0.70 AUC as the reference line our models must clearly beat**.

*Figure 3.5 — black-and-white share by class (`eda_black_white_by_class.png`).
Figure 3.6 — t-SNE, colour vs black and white (`eda_tsne_colour_vs_bw.png`).*

### 3.6 Preprocessing

Frames are extracted at **2 fps** — crimes unfold over seconds, so higher rates mostly add
near-identical frames — and resized to **224×224** with ImageNet normalisation. Sixteen
frames form one **8-second segment**, the unit every model scores. The 11 videos shorter
than one segment are padded by repeating the last frame.

### 3.7 Known issues

Camera type and image quality partly predict the label (3.5). Seven crime classes have at
most five test videos. The class mix shifts between train and test, and the balanced
dataset is unlike real footage. Only test videos carry temporal annotations, and five
events end one or two frames after the video's last frame and are clipped. UCF-Crime comes
from streets, shops and homes rather than shopping centres. The footage shows real people:
no raw frame appears anywhere in this report, in the notebooks or in the prototype without
passing through `crimewatch.privacy.blur_faces`.

---

## 4. Methodology

> **Draft assembled from `config.json`, `splits.py`, `metrics.py` and `train_cnn.py`.
> Fede and Massimo to verify and expand their own subsections.**

### 4.1 Evaluation protocol *(Fede)*

The protocol is fixed before any model is trained, and every result in Section 5 passes
through one shared module.

Validation is carved from the official training split: 15 % of videos, stratified by
class, **split by whole video** with seed 42. Splitting by frame would place near-identical
images in both sets and make the validation score meaningless. An explicit check confirms
no `video_id` appears in two splits.

**The test split is evaluated once per model**, after the decision threshold has been
fixed. Thresholds, early stopping, aggregation choices and model selection all use
validation only. The two ablations in Section 5 are reported on validation alone for the
same reason.

We report **ROC-AUC** as the primary metric because it is threshold-independent and
measures ranking quality, which is what the product does. PR-AUC accompanies it because
deployment is far more imbalanced than our test set. Because the test set holds only 290
videos, every AUC carries a **bootstrap 95 % confidence interval** (1,000 resamples, seed
42). **Frame-level AUC** expands segment scores back to frames and compares them with the
temporal annotations, measuring whether a model fires at the right *moment* and not only on
the right video.

Decision thresholds use a `max_f1` rule on validation. The product argument favours recall:
a missed incident costs more than an extra clip in the queue.

### 4.2 Reference line: image properties only *(Carla)*

Before any network, a logistic regression on brightness, contrast, sharpness and
colourfulness reaches **AUC 0.698 ± 0.033** on the training split under 5-fold
cross-validation (Section 3.5). It contains no image content, so it is the floor a real
model must clear rather than a competing method.

### 4.3 Frame-level CNN *(Massimo)*

**Architecture.** An ImageNet-pretrained backbone — ResNet-18 or EfficientNet-B0
(torchvision `IMAGENET1K_V1` weights) — with the classifier replaced by a new head with
dropout 0.3. Pretrained weights matter here: 1,368 training videos is far too few to learn
visual features from scratch.

**Loss.** `BCEWithLogitsLoss` with `pos_weight`, which lets us price a missed crime above
a false alarm and folds the sigmoid into the loss for numerical stability.

**Optimiser and schedule.** AdamW, weight decay 1e-4, batch size 32, four frames sampled
per video per epoch. Transfer learning runs in two stages: three epochs training the head
on a frozen backbone at learning rate 1e-3, then fine-tuning with the backbone at 1e-4
under a cosine schedule, up to 15 epochs with early stopping on validation video-level AUC
(patience 4). Training the head first prevents large gradients from a randomly initialised
head damaging the pretrained features.

**Augmentation.** RandomResizedCrop, horizontal flip and ColorJitter — framing and
left-right orientation are arbitrary in CCTV, and lighting varies through the day. **No
vertical flips**: surveillance footage is never upside down.

**From frames to a video score.** Frame probabilities are aggregated per video. Three rules
were compared on validation, and the choice was made there, never on test:

| Aggregation | EfficientNet-B0 | ResNet-18 |
|---|---:|---:|
| **Mean over all frames** | **0.943** | **0.929** |
| Top-3 mean | 0.889 | 0.900 |
| Max | 0.880 | 0.894 |

**Mean** wins, which is worth pausing on, because it is the opposite of what the weak-label
story predicts. If a crime video is only 14 % crime, the max over frames should be the
informative statistic and the mean should be diluted by the 86 % of frames that look normal.
That it loses by six points suggests the model is picking up a diffuse, whole-video signal —
scene, lighting, camera — as much as the event itself, which is exactly the shortcut risk
Section 3.5 measures. We report the aggregation we validated and flag that this result is
evidence *for* the shortcut concern, not against it. Segment scores are also written out,
giving the frame-level AUC and the timeline the prototype displays.

**The noisy-label problem.** Every frame of a crime video inherits the label "crime", but
the median crime video is only 14 % crime (Section 3.4), so most of those frame labels are
wrong. Aggregation is what makes this tractable: a video can be scored correctly without
every frame being correct. Multiple-instance learning is the principled treatment of the
same problem and is listed in Section 8 as work we did not complete.

### 4.4 Methods specified but not completed

Three methods were planned and are not in Section 5. A frozen-feature baseline (logistic
regression on cached ResNet-18 features) was specified but never run. A **CNN-LSTM and an
R(2+1)D-18 temporal model were implemented with tests** but the branch was not merged in
time to produce results. Weak-label MIL was not implemented. We report this in Section 8
as a limit on our evidence rather than as a finding about those methods.

---

## 5. Experiments and results

### 5.1 Comparison

| Model | Val AUC | Test ROC-AUC [95 % CI] | PR-AUC | F1 | Recall | Precision | False alarm rate | Frame AUC |
|---|---|---|---|---|---|---|---|---|
| Image properties only *(reference)* | 0.698 ± 0.033 | — | — | — | — | — | — | — |
| **`cnn_efficientnet_b0_binary`** *(selected)* | **0.943** | 0.909 [0.875, 0.940] | 0.902 | 0.836 | 0.857 | 0.816 | 0.180 | 0.781 |
| `cnn_resnet18_binary` | 0.929 | 0.943 [0.917, 0.966] | 0.945 | 0.857 | 0.900 | 0.818 | 0.187 | 0.791 |

**Which row is "our model" is decided by the Val AUC column, not the test column.**
EfficientNet-B0 has the higher validation AUC, so it is the model we selected, the model
the prototype ships, and the model every deployment claim in this report refers to. Its
test ROC-AUC is 0.909. ResNet-18's 0.943 is the higher test number and we report it
openly, but promoting it would mean choosing a model by its test score — leakage by
hindsight, and the one failure the protocol in Section 4.1 is built to prevent. The two
confidence intervals overlap, so there is no evidence either backbone is truly better
(Section 5.3).

At the operating point fixed on validation (`max_f1`, threshold 0.516),
`cnn_efficientnet_b0_binary` gives:

| | Predicted crime | Predicted normal |
|---|---|---|
| **Actually crime** (140) | 120 | 20 |
| **Actually normal** (150) | 27 | 123 |

Recall 0.857, precision 0.816, false-alarm rate 0.180.

### 5.2 Ablations (validation only, ResNet-18)

| Variant | Val AUC | Difference |
|---|---|---|
| Frozen backbone, head only | 0.917 | −0.012 |
| No augmentation | 0.9291 | −0.0001 |
| Full fine-tune with augmentation | 0.9292 | — |

Fine-tuning the backbone is worth about 1.2 AUC points. **Our augmentation set made no
measurable difference** — 0.0001 — which we report rather than dropping the ablation.

### 5.3 Reading the results

**The models clear the shortcut floor.** Image properties alone reach 0.698; our selected
model reaches 0.909 on test. That gap is the evidence the network learned about events
rather than about camera characteristics, and it is the comparison the data in Section 3.5
demands.

**Recall is a business decision.** At the shipped operating point we catch 120 of 140 crime
videos and raise 27 false alarms on 150 normal ones. We chose a recall-weighted threshold
because in triage a missed incident costs more than an extra clip in the queue; the cost is
precision of 0.816.

**The models find the right video more reliably than the right moment.** Frame-level AUC is
0.781 against 0.909 at video level. This matters commercially, because the product's value
is the timeline that tells an operator which eight seconds to watch.

**Our test set is 48 % crime; a shopping centre is not.** Precision of 0.816 is an artefact
of a balanced benchmark, and quoting it as a deployment number would be dishonest. Holding
the measured operating point fixed (recall 0.857, false-alarm rate 0.180) and varying only
the prevalence of crime in the incoming footage:

| Crime prevalence | Precision | Flagged clips per real incident |
|---|---:|---:|
| 48 % *(our test set)* | 81.5 % | 1.2 |
| 5 % | 20.0 % | 5.0 |
| 1 % | 4.6 % | 21.8 |
| 0.1 % | 0.5 % | 211 |

At a plausible 1 % prevalence the operator opens about **22 clips to find one real
incident**. That sounds damning until it is compared with the alternative: 22 clips at
roughly half a minute each is about **eleven minutes of review** against twelve hours of
unranked footage. This is the argument for selling triage rather than detection — the
product does not have to be precise, it has to be ordered. It is also why the false-alarm
rate, not the AUC, is the number a pilot must drive down, and why we report false alarms
per camera per day as a headline pilot metric in Section 2.5.

**We cannot name a best backbone, and that is why the selection rule matters.**
EfficientNet-B0 wins on validation (0.943 vs 0.929) and loses on test (0.909 vs 0.943).
The intervals overlap — [0.875, 0.940] against [0.917, 0.966] — so with 290 test videos
neither result distinguishes the two. Precisely because the difference is noise, the
choice has to be made by a rule fixed in advance rather than by whichever number looks
better afterwards. Ours selects on validation, which hands us the model with the *lower*
test score. We report it that way deliberately: a 0.909 chosen honestly is worth more than
a 0.943 chosen with hindsight, and had we quoted the 0.943 the only thing it would have
measured is our willingness to look at the test set twice.

### 5.4 Error analysis

*[PENDING — Carla, `notebooks/06_error_analysis.ipynb`. To include: per-class recall and
which crime types each model misses; which normal videos produce false positives and
whether they concentrate on dark, black-and-white or crowded footage, which tests the
shortcut risk of Section 3.5; whether errors correlate with duration or brightness; and
segment-timeline plots for one success and one failure.]*

---

## 6. Prototype

The prototype is a Streamlit dashboard for a shopping-centre operator deciding which
recorded clips to review first. The operator uploads one or several clips; the dashboard
scores every 8-second segment, ranks the clips by crime probability and flags those above
a threshold as "Review first". For each clip it plots segment scores over time, highlights
the most suspicious segment and shows three pixelated frames from it, so the operator can
go straight to the relevant moment. A sidebar holds the model selector, the threshold and a
short guide to the limits of the scores. The tool supports a decision but never takes one.

**Design.** The Streamlit file only lays out the page; the logic sits in a separate module
with unit tests. It reuses the tested pipeline — clip → 2 fps frames → features → 8-second
segments → model → segment scores → ranking — so a clip reaches the model in exactly the
format used in training. Every model implements one interface, `VideoScorer`, returning one
crime probability per segment, so adding a trained model takes one line. A clip's score is
the maximum over its segments: one suspicious segment is enough to warrant review, which
suits triage. The threshold defaults to the value chosen on validation.

**Privacy by design.** Each clip is processed in a temporary folder deleted immediately
after scoring; only scores and blurred frames persist, for that session. The single code
path that reads frames for display blurs them in strict mode: a face detector (Wu, Peng &
Yu, 2023) locates faces only to hide them, and any frame whose short side is below 480
pixels — which includes every UCF-Crime frame — is pixelated entirely. Nothing recognises
or identifies people. Streamlit usage statistics are disabled, and clips longer than ten
minutes are refused before any processing.

**Speed.** On an Apple-silicon MacBook, a two-minute clip takes a few seconds end to end,
including frame extraction, features, scoring and blurring.

*Figure 6.1 — ranking view (`app_ranking.png`).
Figure 6.2 — clip detail with segment timeline and pixelated keyframes (`app_clip_detail.png`).
Figure 6.3 — sidebar with model, threshold and limitations (`app_sidebar_limitations.png`).*

---

## 7. Responsible AI

*We are not lawyers. This section states our design decisions and the rules we believe
apply to them.*

### 7.1 Position under the EU AI Act

Regulation (EU) 2024/1689 prohibits a specific list of practices in Article 5, applicable
since 2 February 2025. **We do none of them.** No real-time remote biometric
identification: we never identify anyone, store no templates and keep no watchlists. No
emotion recognition: we classify events. No biometric categorisation: we output one score
per 8-second segment. And we never assess whether an *individual* will commit an offence —
we score footage, and the system has no concept of a person, no identity and no linkage
across clips. That last distinction matters: predictive policing predicts that a *person*
will offend, while we detect that an *event* resembling a crime appears in a *recording*.

On high-risk classification, Annex III point 6 covers law enforcement uses. As built,
CrimeWatch is a private retail tool and performs none of the listed activities. Article
6(3) further exempts systems performing a preparatory task, or detecting patterns without
replacing or influencing a human assessment — which is what a review queue is. Two caveats
we state rather than gloss: the exemption never applies to profiling of natural persons,
and "without influencing" depends on operators not deferring to the queue in practice.

Regulation (EU) 2026/1744, the Digital Omnibus on AI, entered into force on 27 July 2026
and moved Annex III high-risk obligations to **2 December 2027**. Article 5 is unaffected.

**Our proposal originally included alerting police automatically. We decided against it.**
It moves the system toward the law-enforcement high-risk domain, weakens the
preparatory-task argument, and transfers the cost of a false positive onto a member of the
public: an error inside a control room costs an operator ninety seconds, while one that
summons police to a shopper costs that person considerably more.

### 7.2 GDPR and Spanish CCTV rules

Under EDPB Guidelines 3/2019, video footage is **not** Article 9 biometric data merely
because a face is visible; it becomes so only when subjected to technical processing *for
the purpose of uniquely identifying* someone (paras. 74–76). We perform no identification
and store no templates, so the footage remains ordinary personal data under the centre's
existing lawful basis.

The design supports data minimisation concretely. Blurring runs on every frame rendered
anywhere, and blurring that cannot be reversed **counts as erasure** (para. 103). Clips are
processed in a temporary folder deleted after scoring (paras. 120–121). The operator sees
scores and a timeline, with footage only for the flagged segment (para. 24). We add no
cameras, processing feeds the centre already runs (paras. 24–25).

In Spain, Article 22 of Ley Orgánica 3/2018 requires images to be deleted within a
**maximum of one month**, except where kept to evidence offences, in which case they go to
the competent authority within **72 hours**. CrimeWatch must not become a reason to retain
footage longer: our cached features are derived from frames the centre already holds, and
the system should inherit the centre's retention policy.

**Triage is itself data minimisation.** An operator scrubbing three hours of footage has
viewed three hours of other people going about their day. A queue that surfaces four
minutes means fewer people's images are looked at by a human at all.

### 7.3 Dataset bias

The paper does not state where any of the footage was filmed, and the authors searched in
several languages, so **geographic origin and demographic composition are undocumented and
unmeasurable from the data we hold**. We cannot audit a bias we cannot see, and we say so
rather than guessing in either direction.

What we *can* measure is worse than demographics in one respect. Crime videos in this
dataset are systematically different footage — less sharp, five times more often black and
white — and image properties alone separate the classes at AUC 0.698 (Section 3.5). A
system that fires partly on image quality would concentrate its attention on particular
cameras, times of day and areas of a centre, and therefore on whoever happens to be there.
That is a disparate-impact risk arising from a measurable property of the data, and it
remains checkable in deployment even where demographics are not.

Independent re-annotation of UCF-Crime found the lowest inter-annotator agreement of three
datasets studied (**Fleiss' κ = 0.51**), with Stealing, Shoplifting and Burglary re-labelled
Normal by 30 % or more of annotators (Liu et al., 2025). The ground truth we evaluate
against is itself uncertain.

### 7.4 Risks and mitigations

**False positives.** Our selected model flags 27 of 150 normal test videos. In deployment,
where crime is a tiny fraction of footage, most alarms would be false even at this
accuracy. Mitigation: a human reviews every flag, no automated consequence follows, no
identity is attached, and false alarms per camera per day is a headline pilot metric.

**Automation bias.** If operators stop watching anything unflagged, our recall becomes the
system's recall — and we miss 14 of 140 crime videos. Mitigation: present a queue rather
than a verdict, show the score and timeline so the operator sees why, and train operators
that unflagged footage is not cleared footage.

**Misuse and function creep.** No identification capability exists to repurpose, blurring is
a code dependency rather than a setting, and staff monitoring is out of scope.

**Model drift.** New layouts, cameras and crowd patterns degrade performance silently;
mitigation is scheduled re-evaluation on the centre's own incidents rather than assumed
stability.

**Opacity.** The per-segment timeline is the explanation — it shows which eight seconds
drove the score. That is the honest limit: we can point at *when*, not *why*.

---

## 8. Conclusions and next steps

We set out to turn an academic anomaly-detection benchmark into a triage tool for a named
commercial user, and the core of that works. Our selected model — a fine-tuned
EfficientNet-B0, chosen on validation before the test split was touched — reaches test
ROC-AUC 0.909 (95 % CI 0.875–0.940) and catches 120 of 140 crime videos at a
recall-weighted operating point. It clearly beats the 0.698 reached by image properties
alone, which is the comparison that matters on a dataset where crime footage is
systematically lower quality. A working prototype demonstrates the ranked-review workflow
with privacy enforced in code.

What the numbers do not support is equally clear. We cannot say which backbone is better:
validation and test disagree, the intervals overlap, and ResNet-18's higher test score
(0.943) is one we decline to headline because our selection rule is fixed on validation. We cannot say whether temporal
modelling or weak-label learning would help, because we completed one architecture family.
We cannot claim the system would work in a Spanish shopping centre: the training footage is
uniformly 320×240, the largest crime class is road accidents, and the class our customers
care about most — Shoplifting — has 29 training videos and the noisiest labels in the set.
And we make no claim about theft reduction, having no deployment and no control group.

**Next steps**, each tied to something we hit:

1. **Complete the model comparison.** A frozen-feature baseline and the already-implemented
   CNN-LSTM would tell us whether fine-tuning and temporal modelling earn their cost.
2. **Train on temporal annotations, not just evaluate on them.** The median crime video is
   86 % normal footage; multiple-instance learning is the standard answer and we did not
   reach it.
3. **Attack the shortcut directly.** Match normal and crime footage on brightness and
   sharpness, or augment aggressively against it, and re-measure the 0.698 floor.
4. **Run a pilot.** One centre group, three months, measured on reviewed minutes per
   incident found — the only honest route to the operational claims in Section 2.

---

## 9. Contribution table

*Built from `git log --all` (91 commits, 3–18 November, across 20 pull requests). Author
names merged across GitHub identities. Each member confirms their own row.*

| Member | What they built |
|---|---|
| **Santiago Landínez** | Repository skeleton and shared conventions; the data pipeline (ffmpeg frame extraction, ResNet-18 feature caching, metadata, dev subset, team packaging); SLURM jobs and cluster documentation; the I3D feature download and crop averaging; the Streamlit dashboard and its screenshots; report drafts for the data pipeline and prototype |
| **Carla Palmes** | Face blurring with YuNet and a strict whole-frame fallback; the shared colour-blind-safe plot style and figure helpers; the full exploratory data analysis — class balance, train/test shift, event durations, crime coverage, image quality, the shortcut check and t-SNE; the Data section; error-analysis helpers and notebook 06 |
| **Massimo Vitale** | The PyTorch datasets used by every model, with tests; the frame-level CNN (ResNet-18 and EfficientNet-B0) with the scorer wrapper and frame aggregation; two-stage fine-tuning in `train_cnn.py` with validation-only choices and a single test evaluation; the trained results and two ablations; the 14-class task |
| **Federico Mendez** | The evaluation module every result passes through: validation-only threshold rules, bootstrap AUC confidence intervals, frame-level AUC against the temporal annotations, `save_results` and the comparison-table builder. Stratified splits from the official lists, with leakage checks |
| **Sofia Paparo** | Temporal models: CNN-LSTM over cached features and R(2+1)D-18, with training code and tests *(implemented; branch not merged in time to produce results)* |
| **Hamza Almadi** | Report structure and page budget; the business case with sourced market figures; the Responsible AI section; the results summary and comparison table; the slides outline; Q&A preparation for the team; the AI-use declaration; assembly of this report |

*Commit counts are deliberately omitted: two commits delivered the entire evaluation module,
while many others are small edits. The table records what was built.*

---

## 10. Declaration of AI-assistant use

*[TEMPLATE — to complete together before submission. See `docs/ai_use_declaration.md`.]*

We used AI assistants throughout this project, primarily Claude Code for implementation. A
shared `CLAUDE.md` in the repository set common rules for every member's sessions, covering
file ownership, the no-leakage data rules, the results format, and an explicit instruction
never to invent results, numbers or citations.

Every member wrote or directed the code for their own files, read the diff before
committing, and can explain it. All numerical results come from code we ran ourselves; no
figure in this report was produced by an assistant without being computed from `results/`.
External sources were opened and checked before being cited, and claims we could not verify
are marked as assumptions or omitted — including a widely cited industry statistic on
operator attention, which we dropped after failing to trace it to its source.

| Member | Used an assistant for | Verified how |
|---|---|---|
| *[each member completes their own row]* | | |

---

## References

- Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos. *CVPR*.
- Donald, C., Donald, F., & Thatcher, A. (2015). Work exposure and vigilance decrements in closed circuit television surveillance. *Applied Ergonomics*, 47, 220–228.
- Liu, Y., Wu, Z., Li, Y., & Yang, Y. (2025). Rethinking Metrics and Benchmarks of Video Anomaly Detection. arXiv:2505.19022.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*. Weights: torchvision `IMAGENET1K_V1`.
- Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *ICML*. Weights: torchvision `IMAGENET1K_V1`.
- Wu, W., Peng, H., & Yu, S. (2023). YuNet: A tiny millisecond-level face detector. *Machine Intelligence Research*, 20(5), 656–665. OpenCV Model Zoo, MIT licence.
- Viola, P., & Jones, M. (2001). Rapid Object Detection using a Boosted Cascade of Simple Features. *CVPR*.
- van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *JMLR*, 9, 2579–2605.
- Regulation (EU) 2024/1689 (AI Act); Regulation (EU) 2026/1744 (Digital Omnibus on AI).
- EDPB (2020). *Guidelines 3/2019 on processing of personal data through video devices*, v2.0.
- Ley Orgánica 3/2018 (LOPDGDD), Art. 22; Ley 5/2014 de Seguridad Privada.
- Centre for Retail Research. *Comparing the cost of retail crime across the UK, US and Europe* (2018–19 data).
- Grand View Research. *Video Analytics Market Size Report*.
- Asociación Española de Centros y Parques Comerciales (AECC), 2025 figures.
- Streamlit. <https://streamlit.io>
