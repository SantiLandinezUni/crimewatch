<!--
Assembled by Hamza, 18 Nov 2026, from docs/*.md and results/*/metrics.json.
Ready to paste into the Google Doc. Page budget per docs/report_outline.md; target 13-14 of the
allowed 10-15 pages.

STATUS OF EACH SECTION
Updated 27 Nov. Massimo's sections (4.3, 4.4, 5.4) and Carla's (3, 5.5) are final, from
their own documents. Sofia (4.5) and Fede (4.6) have not sent theirs; those are PROVISIONAL.
  1  Executive summary      REWRITTEN against all six models
  2  Problem and business   FINAL (Hamza)
  3  Data                   FINAL (Carla), pasted from docs/data_section.md, 27 Nov
  4  Methodology            4.1-4.2 Hamza/Fede; 4.3-4.4 Massimo (final); 4.5 Sofia and
                            4.6 Fede are PROVISIONAL — ** they must verify or replace **
  5  Experiments            5.1-5.3 assembled by Hamza from results/; 5.4 Massimo (final);
                            5.5 Carla (final, from docs/section_error_analysis.md)
  6  Prototype              FINAL (Santi), trimmed from docs/section_prototype.md
                            ** app still ships the selected model's threshold — confirm **
  7  Responsible AI         FINAL (Hamza), condensed from docs/responsible_ai.md
  8  Conclusions            REWRITTEN — the convergence result is the headline
  9  Contribution table     Each member to confirm their own row
 10  AI-use declaration     Group paragraph — each member to confirm their own line

  OPEN: figures are referenced by filename and not yet embedded; page count vs the 15-page
  limit; results/cnn_lstm holds a Transformer (name kept deliberately, see 4.5).
-->

# CrimeWatch: Flagging Crime Events in CCTV Video

**IE University — AI: Machine Learning & Analytics — Prof. Paula Delgado-Santos**

Santiago Landínez · Federico Mendez · Massimo Vitale · Sofia Paparo · Carla Palmes · Hamza Almadi

---

## 1. Executive summary

The control room of a shopping centre has more camera feeds than any single operator can watch. The best evidence available says professional CCTV operators only detect half of the behaviour they are looking for, under laboratory conditions with a single camera. The constraint is attention and not judgment, which is why this is not a detection problem but a triage problem.

CrimeWatch takes recorded clips and ranks them by the probability that they contain a crime, and shows the operator which eight seconds of each clip to watch. We trained and compared six different models on UCF-Crime, using 1,900 real surveillance videos covering 13 different types of crime. We evaluated each of them on the official 290-video test split, under a protocol that touches the test set once per model.

The model we selected is a fine-tuned EfficientNet-B0, chosen on validation with an AUC of 0.943 before the test was touched. On test it reaches ROC-AUC **0.909 (95 % CI 0.875–0.940)**, catching 120 out of 140 crime videos and raising 27 false alarms on 150 normal ones.

Image properties alone — brightness, sharpness, colour, no content — reach 0.698 on the same data, so that gap is evidence that our network learned about events rather than about the cameras. A Streamlit prototype demonstrates the workflow with every displayed frame pixelated.

The finding that changed how we read our own work is that architecture is not the bottleneck. All six models, from a linear probe on frozen ImageNet features to weak-label MIL, land between 0.897 and 0.943 with overlapping confidence intervals. Only MIL escapes the tie, and only on localisation — frame-level AUC 0.807 against 0.775 to 0.791 — and it is the one model not supervised on frame labels.

The sharpest limitation is a bound on what we can claim. The binary model we ship flags around 76 % of shoplifting videos as crime, in line with the 60–100 % it achieves across the other classes. The 14-class model, asked to name which crime, scores F1 = 0 on shoplifting and macro-F1 0.209. So CrimeWatch surfaces the right clip and cannot label what is in it, and we make no product claim about crime type

## 2. Problem, users and business value

### 2.1 The operator problem

*The operator is not expected to be better than a machine. They are asked to* ***divide fixed attention across a growing number of screens*** *for a whole shift. Donald, Donald and Thatcher (2015) measured this with 42 full-time CCTV operators and 31 novices on a 90-minute single-camera video of staged theft: operators detected* ***about half*** *of the targets, with a high false-alarm rate, and while specialists held performance through the first hour, generalists degraded. Half of what matters is missed with one camera and a participant who knows they are being tested, and staffing specialists on every screen is not economic —* ***which makes this a triage problem****. The operator needs the twelve minutes worth watching out of twelve hours, ranked and with a reason attached, not a system that decides whether a crime occurred;* ***a human still makes every call****. We do not use the widely repeated claim that operators miss 95 % of activity after 22 minutes, which traces only to secondary citations of a 1999 NIJ guide we could not verify.*

### 2.2 Who the user is

The **end user** is an operator in the control room. The **buyer** is the centre manager or contracted security provider, buying on cost per incident handled and on liability rather than model accuracy. The **data protection officer** approves anything that touches camera data. We **deliberately exclude law enforcement**: routing automated alerts to police changes the system's regulatory position and shifts the cost of a false positive onto a member of the public (Section 7.1).

### 2.3 Market

European retail crime cost almost **$26 bn (€21.3 bn)** a year, about **$76.90 per head**,
with average shrinkage of **1.44 %**, across 328 retailers running ~48,000 stores in eight
countries including Spain (Centre for Retail Research, 2018–19 data) — an order of
magnitude, not a current figure. For context, the global video-analytics market was
**USD 12.7 bn in 2024**, projected at **USD 37.8 bn by 2030** (Grand View Research).

Our beachhead is the Spanish shopping-centre estate: **592 centres and retail parks**,
**€58.5 bn in sales**, **1,955 million visits** in 2025 (Asociación Española de Centros y
Parques Comerciales) — a market where every prospect can be named.

### 2.4 Competitive landscape and what is ours

Incumbent vendors (Genetec, Milestone, Avigilon, BriefCam) sell analytics as modules on
systems a centre already owns; Genetec publishes SaaS rates of $149–199 per camera per
year. The closest AI-native competitor is **Veesion** (Paris) — shoplifting-gesture
detection with live staff alerts, €38 m Series B in May 2025, 5,000+ stores in 25 countries
— and its existence is the best evidence that buyers pay to solve this.

We differ on four axes: the user is the control-room operator, not an integrator or store
staff; the interaction is a ranked review queue with a per-segment timeline, not live push
alerts; blurring is enforced in code, not offered alongside recognition features; and our
evidence is published AUC with confidence intervals, not vendor-stated performance.

**What we claim as original.** Five things: we reframe an academic benchmark as a
review-triage tool for a named commercial user; the output is a ranked queue with a
timeline showing *where* to look, built for the attention problem in 2.1 rather than
real-time interception; face blurring is a hard dependency of every code path that renders
a frame, including our own figures, not a policy commitment; we evaluate at frame level
against the temporal annotations, reporting where a model fires and not only whether; and
we test and report a shortcut in the data — image quality alone predicts the label at AUC
0.698 — which most published work on this benchmark does not check.

### 2.5 Business model

An **annual licence per site**, tiered by camera count, sold as an overlay on the centre's
existing cameras and VMS. No hardware, no per-incident pricing.

| Tier | Cameras | Licence / year |
|---|---|---|
| Small centre | under 60 | €4,500 |
| Mid centre | 60–150 | €9,000 |
| Large centre | over 150 | €15,000 |

A pricing hypothesis benchmarked against the one published competitor rate we found, not
validated with customers. At €60–150 per camera per year it sits below the system it
augments, and a €9,000 licence is under half the €20,781 gross cost of a security guard
under the 2026 collective agreement. The defensible claim is not replacing a guard: it is
that the same team covers more cameras and spends less of the shift scrubbing footage.

Sized bottom-up, 592 Spanish centres at an average €9,000 is **about €5.3 m a year at
complete market capture**. That is small, and we state it rather than quoting the global
forecast and implying a slice of it. Spain is a proving ground; the path out is retail
chains, then transport and logistics, then Europe under the same regulatory frame.

**Cost to serve, estimated.** At 2 fps per camera and a conservative 500 frames/s of
sustained inference, one mid-range cloud GPU covers ~250 cameras, about two sites. At
~€0.35 per GPU-hour that is ~€3,000 per GPU-year, or **€1,200–1,500 per site per year**
with storage and headroom — a gross margin in the mid-80s against a €9,000 licence, still
positive if our throughput estimate is wrong threefold. This is arithmetic from published
hardware rates, not a benchmark we ran, and it is most sensitive to cameras per site, the
one figure we could not source.

**We do not claim CrimeWatch reduces theft.** No deployment, no control group, a 290-video
test set. A three-month pilot would measure what we do claim: minutes reviewed per incident
found, recall on crime, false alarms per camera per day, and time to the relevant
segment.

---

## 3. Data

### 3.1 Source

We work with **UCF-Crime** (Sultani, Chen & Shah, 2018), a set of 1,900 untrimmed real-world
surveillance videos (127.5 hours in total). Half of them (950) show one of 13 crimes (Abuse, Arrest,
Arson, Assault, Burglary, Explosion, Fighting, Road Accidents, Robbery, Shooting, Shoplifting, Stealing,
Vandalism) and the other 950 are normal. We downloaded the official release from the authors rather
than a third-party copy and kept their official train/test split. For every class and both splits
our counts match Table 2 of the paper exactly. Since the dataset is for research use only, videos,
frames and features are never committed or shared outside the team.

The labels come at two levels. **Training videos only have a video-level label** ("this video contains
a robbery"), which says nothing about *when* it happens. For the **test crime videos we also have
temporal annotations**, meaning the start and end frame of each crime event (156 events in 140 videos,
with 16 videos containing two events).

### 3.2 Splits and class balance

| | Train | Validation | Test |
|---|---|---|---|
| Videos | 1,368 | 242 | 290 |

In the official training split (our train + validation) 50.3 % of the videos are crimes and in the
test split 48.3 %. We built the validation set from 15 % of the official training videos, stratified
by class and split by whole video (seed 42). Its class mix differs from training by at most 0.3
percentage points. As for the test set, it is used only for the final evaluation.

The **binary task is balanced** by design, which is not what happens in reality. In a real shopping
centre crime is a tiny fraction of the footage and most alarms would be false even for a good model.
The **14-class task**, on the other hand, **is imbalanced**. Normal has 800 videos in the official training split, while
the crimes go from 27 (Shooting) to 145 (Robbery) (Figure 3.1). We also found that the **test mix differs
from training**. Shooting is 1.7 % of training but 7.9 % of test and Robbery 9.0 % vs 1.7 % (Figure
3.2). Seven crime classes have five or fewer test videos. For those, the per-class test scores are
only indicative.

*Figure 3.1.* `eda_train_videos_per_class.png`. *Figure 3.2.* `eda_class_share_train_vs_test.png`.

### 3.3 Video properties

All videos are **320×240 pixels** and 1,889 of them run at 30 fps (the other 11 training videos are
at 25 or 29.97 fps). Lengths go from 3.5 s to about 9 hours. A typical crime video and a typical
normal video are equally long (median 70.9 s vs 72.0 s). Still, a few very long normal videos push the
normal mean up to 355 s, against 128 s for crime (Figure 3.3). This matters because our models score
8-second segments. Even though the videos are 50/50, **73.8 % of the training segments come from
normal videos** and the 19 longest videos (1 % of all videos) provide 31.1 % of all segments.
Training therefore needs per-video sampling (all our models give each video the same weight). On top of that, if a model scores a video by its highest
segment, long normal videos have more chances to produce a false alarm (we check this in Section 5.5).

*Figure 3.3.* `eda_video_length_by_class.png`.

### 3.4 The weak-label problem (crime coverage)

Crimes are short. The median event lasts 8.0 s and 51 % of the events last at most one segment
(8 s). With the temporal annotations we measured what share of each test crime video actually shows
the crime (Figure 3.4). For the median crime video it is only **14 %** and in 71 % of crime videos
it is under a quarter. Counted in segments, the median crime video has 2 crime segments out of 8. If
we labelled every segment of a crime video as "crime", about three labels in four would be wrong. This
number is the weak-label problem and it is one of the reasons we try multiple-instance learning and
look at the most suspicious segment of each video. Shoplifting, the most relevant crime for our users,
is among the most diluted classes (median coverage 10.7 %, median event 5.7 s) and has only 29
videos in the official training split.

<p style="text-align:center;margin:6pt 0 2pt"><img src="../results/figures/eda_crime_coverage_hist.png" style="height:4.8cm;max-width:100%"></p>

<p style="text-align:center;font-size:9pt;margin:0 0 6pt"><strong>Figure 3.4.</strong> Share of each test crime video that is actually annotated as crime. The median is 14 %. By class: `eda_crime_coverage_by_class.png`.</p>

### 3.5 Lighting, image quality and a shortcut risk

On 16 sampled frames per video we measured brightness, contrast, sharpness (variance of the
Laplacian) and colourfulness. Crime videos turned out to be **less sharp** (median 1,236 vs 1,755)
and **five times more often black and white** (13.2 % vs 2.6 %). Most of these are night-time crimes,
such as Stealing (36 %), Arson (28 %) and Burglary (24 %) (Figure 3.5). None of these camera
properties can see a crime. Yet on the training split they separate crime from normal with **AUC
0.698 ± 0.033** (logistic regression, 5-fold cross-validation). A t-SNE map of the mean ResNet-18
features of each video tells the same story, as black-and-white videos form their own group and most
Arson and Stealing videos sit in it (Figure 3.6). Part of what any model learns could then be the
camera instead of the crime. For that reason we treat 0.70 AUC as a reference line our models must
clearly beat and in the error analysis (Section 5.5) we check the false alarms on dark and
black-and-white footage.

<p style="text-align:center;margin:6pt 0 2pt"><img src="../results/figures/eda_tsne_colour_vs_bw.png" style="height:5.4cm;max-width:100%"></p>

<p style="text-align:center;font-size:9pt;margin:0 0 6pt"><strong>Figure 3.6.</strong> t-SNE of mean ResNet-18 video features, coloured by whether the video is black and white. The black-and-white videos form their own group. Figure 3.5, black-and-white share by class: `eda_black_white_by_class.png`.</p>

### 3.6 Preprocessing

Frames are extracted at **2 fps** (crimes unfold over seconds and higher rates mostly add
near-identical frames) and resized to **224×224**, the input size of ImageNet-pretrained backbones,
with ImageNet normalisation. Sixteen frames make one **8-second segment**, the unit every model
scores. The 11 videos shorter than one segment are padded by repeating their last frame. More details
are in the project README.

### 3.7 Known issues

- **Shortcuts.** Camera type and image quality partly predict the label (Section 3.5).
- **Small test classes.** Seven crime classes have at most five test videos.
- **Train/test shift.** The class mix changes between train and test. Also, the dataset is
  balanced, unlike real footage.
- **Annotations.** Only test videos are annotated in time. Five events end 1 or 2 frames after the
  video's last frame and we clip them.
- **Setting.** UCF-Crime comes from many places (streets, shops, homes), not from shopping centres.
- **Many different cameras.** The videos come from many cameras, each with its own angle, distance,
  lighting and quality. The dataset doesn't say which camera each video comes from. This makes the
  same crime look very different from one video to another and it is part of why the models can learn
  the camera instead of the action (Section 3.5).
- **Privacy.** The footage shows real people. We never show raw frames. Any frame that is shown goes
  through `crimewatch.privacy.blur_faces` and the figures in this section only show statistics.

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
### 4.3 Baseline: frozen ResNet-18 features + logistic regression *(Massimo, on Fede's model)*

**Model.** The baseline (written by Fede in `models/baseline.py`) explores the result
achieved by not training any network at all. Each frame is fed through a frozen pretrained
ResNet-18 (He et al., 2016) initialised from the torchvision IMAGENET1K_V1 weights and
converted to a 512-dimensional representation. The representations for each 8-second window
(16 frames at 2 fps) are averaged and passed through a **logistic regression** (Pedregosa
et al., 2011) with L2 regularisation and standardisation, yielding a probability of crime
for each window. As with the deep models, all windows within a crime clip are assigned the
label "crime" (weak labels, Section 3), and the clip's overall score aggregates its window
scores. Each window is weighted by 1 / number of windows in the clip so long clips do not
over-predict, and the two classes are then scaled to equal total weight.

**Validation choices.** The aggregation method (mean, max or top-3 mean) and the
regularisation strength C ∈ {0.001, 0.01, 0.1, 1} were chosen together on validation video
AUC. The strongest regularisation, C = 0.001, and **mean** aggregation won
(`results/baseline_logreg/config.json`). The decision threshold was set by max F1 on
validation. The test set was used once.

**Why this is a fair baseline.** It uses the same 8-second windows, the same frames, the
same pretrained backbone, the same metrics and the same validation-only choices as the deep
models. The only difference is that nothing is learned beyond a linear classifier on top of
frozen features. So any gain from the frame-level CNN (4.4) is the gain from fine-tuning,
and any gain from the temporal and MIL models (4.5, 4.6) is the gain from modelling time or
from using the weak labels properly.

**Results.** Validation AUC 0.922; test ROC-AUC 0.921 [95 % CI 0.889–0.950]; frame-level
AUC 0.784 (`results/baseline_logreg/metrics.json`). This is a very strong baseline:
ImageNet features are already discriminative enough to separate most crime videos from
innocuous ones. All models are compared in Section 5.1.

### 4.4 Frame-level CNN *(Massimo)*

**Idea.** The simplest deep model for this task uses an image-recognition CNN that
processes one frame at a time, assigns each frame a probability of coming from a crime
video, and combines those scores into a video score. It has no motion awareness, but it is
a useful reference point.

**Architecture.** Two ImageNet-pretrained encoders from torchvision (Deng et al., 2009),
both with IMAGENET1K_V1 weights:

- **ResNet-18** (He et al., 2016), identical to the baseline's backbone;
- **EfficientNet-B0** (Tan & Le, 2019), more accurate on ImageNet with fewer parameters.

Both are small enough to run entirely on a laptop CPU in the prototype. With only 1,368
training videos we do not train a visual representation from scratch; instead we replace
the original classifier with Dropout(0.3) → Linear(1). Frames are ImageNet-normalised
(Section 3) and resized to 224 × 224.

**Two-stage transfer learning.**

- *Stage 1:* only the new head trains, at learning rate 1e-3, with the backbone frozen —
  the large gradients from a randomly initialised head would otherwise damage the
  pretrained features. Three epochs.
- *Stage 2:* the final block of the backbone also trains (`layer4` in ResNet-18, the last
  two stages of EfficientNet-B0) at a 10× smaller learning rate (1e-4 against the head's
  1e-3), with cosine decay (Loshchilov & Hutter, 2017), so the high-level features adapt
  gradually to CCTV imagery.

**Loss, optimiser and data.**

- **Loss:** binary cross-entropy on logits with `pos_weight` = normal videos ÷ crime videos
  in the training split. The split is nearly balanced, so `pos_weight` = 0.99
  (`config.json`); it has little effect here but is included so the loss stays correct
  under a shifted class distribution.
- **Optimiser:** AdamW (Loshchilov & Hutter, 2019), weight decay 1e-4, batch size 32.
- **Frames per epoch:** four random frames per training clip.
- **Augmentation:** colour jitter (brightness, contrast, saturation), random horizontal
  flip, and random resized crop at 80–100 % of frame size — simulating variation in capture
  conditions (shot type, day against night). A flipped fight is still a fight. No vertical
  flips, which do not occur in CCTV footage.
- **Compute:** a single GPU on the IE cluster; roughly 10 s per epoch (`history.csv`).

**Early stopping.** Each validation video is scored at 16 evenly spaced frames and
validation AUC is computed every epoch. Training stops after 15 epochs, or after 4
consecutive epochs without improvement. The selected epoch is 4 for EfficientNet-B0 and 5
for ResNet-18. This matters: once the final block is unfrozen, training loss falls while
validation loss rises (Figure 4.1), which is overfitting to the training videos.

<p style="text-align:center;margin:6pt 0 2pt"><img src="../results/figures/cnn_efficientnet_b0_binary_learning_curves.png" style="height:4.8cm;max-width:100%"></p>

<p style="text-align:center;font-size:9pt;margin:0 0 6pt"><strong>Figure 4.1.</strong> Learning curves of the EfficientNet-B0 frame CNN. Once the final block is unfrozen, training loss falls while validation loss rises.</p>

**Noisy labels and aggregation.** UCF-Crime says *whether* a training clip contains a crime,
not *when* (Section 3). Every frame of a crime clip is therefore labelled crime, including
frames in which nothing is happening, so the model sees a large number of wrong labels. At
prediction time we mitigate this by aggregating across all frames of a video, with the rule
chosen on **validation** (Table 4.1). For both backbones the mean beats top-3 mean and max:
a single frame can look suspicious by chance, whereas a crime clip usually contains many
mildly suspicious frames. For localisation, each 8-second window is scored by the mean of
its 16 frames.

**Table 4.1** — Validation AUC by aggregation rule, every frame of the 242 validation videos
scored (`metrics.json → val_auc_by_aggregation`).

| Backbone | Mean | Max | Top-3 mean |
|---|---:|---:|---:|
| ResNet-18 | **0.929** | 0.894 | 0.900 |
| EfficientNet-B0 | **0.943** | 0.880 | 0.889 |

**Ablations (validation only).** Two ResNet-18 variants were trained without touching the
test set; the figures are in Section 5.2. Unfreezing the final block is worth about 1.2 AUC
points (0.929 against 0.917), and augmentation made no observable difference (0.9291 against
0.9292). Our best hypothesis for that null result is that a new random frame is drawn each
epoch and consecutive frames from a fixed CCTV camera already vary naturally in pose,
lighting and appearance, so colour, flip and crop augmentation adds little. It is retained
because it appears harmless and should help on cameras less like UCF-Crime's.

**Model choice and the one test evaluation.** Epoch, aggregation rule and decision threshold
were all selected on validation; each model was then evaluated on test once.
**EfficientNet-B0 was selected** for its better validation AUC (0.943 against 0.929) and is
the model the prototype ships: test ROC-AUC 0.909 [95 % CI 0.875–0.940], recall 0.857,
false-alarm rate 0.180 (`metrics.json`). ResNet-18 reaches 0.943 [0.917–0.966] on test and we
did not switch — Section 5.1 sets out why, and why 290 test videos cannot distinguish the
two CNNs from the baseline's 0.921 [0.889–0.950].

**Limitations.** Frame-based models do not capture motion. Crimes that are actions over time
— robbery, shoplifting, an arrest — can look like normal behaviour in any single frame.
Localisation is markedly weaker than detection (video AUC 0.909 against frame AUC 0.781 for
EfficientNet-B0): the model is better at telling whether a video is suspicious than at
telling when.

### 4.5 Temporal model *(Sofia)*

> **[PROVISIONAL — Sofia has not sent her section. Drafted from `config.json` and
> `results/cnn_lstm/search.csv`; she must verify or replace it.]**

A sequence model over the cached per-segment features, so that order is available to the
classifier rather than discarded by averaging. Two encoders were implemented — an LSTM and
a Transformer encoder — and eight configurations (hidden size 128 or 256, k = 1 or 3, both
encoders) were compared on validation. The **Transformer encoder at hidden 128, k = 3** won
with validation AUC 0.9119, narrowly ahead of the best LSTM at 0.9108; the full search is in
`results/cnn_lstm/search.csv`. Trained with dropout 0.3, AdamW, gradient clipping at 1.0 and
early stopping on validation AUC with patience 5.

> **A note on naming.** The results directory is called `cnn_lstm` but contains the
> Transformer (`config.json` records `encoder: transformer`). The folder name is historical
> and is kept because the code, tests and README all use it; this report calls the model
> the temporal Transformer.

### 4.6 Weak-label multiple-instance learning *(Fede)*

> **[PROVISIONAL — Fede has not sent his section. Drafted from
> `results/mil_i3d/config.json`; he must verify or replace it.]**

Every other model here treats the weak labels as noise to be averaged out. MIL treats them
as the actual supervision signal, which is why we kept it in scope: it is the only method we
specified that attacks the labels rather than the architecture.

Following Sultani, Chen and Shah (2018), each video is a **bag of 32 temporal segments** and
only the bag carries a label. The scorer is an MLP (2048 → 512 → 32 → 1, ReLU, dropout 0.6,
sigmoid) over public I3D features, trained with a **ranking hinge loss** that pushes the
highest-scoring segment of a crime bag above the highest-scoring segment of a normal bag,
plus temporal-smoothness and sparsity terms (λ = 8 × 10⁻⁵ each), encoding the priors that
anomaly scores vary slowly and that few segments are anomalous. Adagrad, learning rate
10⁻³, batch 30 bags, 100 epochs with patience 15; the reported model is the epoch with the
best **validation** video AUC (epoch 58). Video score is the max over segments, which is
what the ranking loss optimises.

The loss never sees a frame label, so nothing about where the crime is has to be assumed —
which is why Section 5.3 finds this is the only model that improves localisation.
## 5. Experiments and results

### 5.1 Comparison table *(Fede)*

> **[The validation strategy and the metric definitions are Fede's, in Section 4.1. The
> table below is assembled from `results/comparison_table.csv` and each model's
> `metrics.json`; Fede must confirm the numbers he owns.]**

| Model | Val AUC | Test ROC-AUC [95 % CI] | PR-AUC | F1 | Recall | Precision | False alarm rate | Frame AUC |
|---|---|---|---|---|---|---|---|---|
| Image properties only *(reference)* | 0.698 ± 0.033 | — | — | — | — | — | — | — |
| **`cnn_efficientnet_b0_binary`** *(selected)* | **0.943** | 0.909 [0.875, 0.940] | 0.902 | 0.836 | 0.857 | 0.816 | 0.180 | 0.781 |
| `cnn_resnet18_binary` | 0.929 | 0.943 [0.917, 0.966] | 0.945 | 0.857 | 0.900 | 0.818 | 0.187 | 0.791 |
| `baseline_logreg` *(frozen features)* | 0.922 | 0.921 [0.889, 0.950] | 0.926 | 0.853 | 0.893 | 0.817 | 0.187 | 0.784 |
| `cnn_lstm` *(Transformer encoder)* | 0.912 | 0.925 [0.891, 0.955] | 0.898 | 0.856 | 0.807 | **0.911** | **0.073** | 0.780 |
| `cnn_efficientnet_b0_multiclass` *(collapsed)* | 0.939 | 0.897 [0.858, 0.931] | 0.893 | 0.791 | 0.743 | 0.846 | 0.127 | 0.775 |
| `mil_i3d` *(weak-label MIL)* | 0.931 | 0.928 [0.896, 0.956] | 0.924 | 0.863 | 0.879 | 0.848 | 0.147 | **0.807** |

**Which row is "our model" is decided by the Val AUC column, not the test column.**
EfficientNet-B0 has the higher validation AUC, so it is the model we selected and the one
the prototype ships; every deployment claim here refers to it. ResNet-18's higher test score
(0.943) is reported openly, but promoting it would mean choosing a model by its test score —
the one failure the protocol in Section 4.1 exists to prevent — and the two intervals
overlap, so there is no evidence either backbone is better.

At the validation-fixed operating point (`max_f1`, threshold 0.516) the selected model flags
120 of the 140 crime videos and 27 of the 150 normal ones: recall 0.857, precision 0.816,
false-alarm rate 0.180. `cnn_lstm` at its own threshold (0.676) flags 113 and 11 — twenty
fewer true positives, **seventeen fewer false alarms** (Section 5.3).

<p style="text-align:center;margin:6pt 0 2pt"><img src="../results/figures/roc_baseline_vs_models.png" style="height:6.4cm;max-width:100%"></p>

<p style="text-align:center;font-size:9pt;margin:0 0 6pt"><strong>Figure 5.1.</strong> Test ROC curves for five of the six models. The curves are indistinguishable over most of the range, which is the convergence result stated above.</p>

### 5.2 Ablations (validation only, ResNet-18)

| Variant | Val AUC | Difference |
|---|---|---|
| Frozen backbone, head only | 0.917 | −0.012 |
| No augmentation | 0.9291 | −0.0001 |
| Full fine-tune with augmentation | 0.9292 | — |

Fine-tuning the backbone is worth about 1.2 AUC points. **Our augmentation set made no
measurable difference** — 0.0001 — which we report rather than dropping the ablation.

### 5.3 Reading the results

**Every model clears the shortcut floor.** Image properties alone reach 0.698; all six
clear it by at least nineteen points. That gap is the evidence the networks learned about
events rather than about camera quality, and it is the comparison Section 3.5 demands.

**Architecture is not the bottleneck. The data is.** Six methods — a linear probe on frozen
features, two fine-tuned CNNs, a temporal Transformer, a 14-class head and weak-label MIL —
land between 0.897 and 0.943, with every confidence interval overlapping every other. The
baseline is the uncomfortable one: it never updates a convolutional weight and reaches
0.921, above the model our rule selected. What limits us is not the models' capacity to
represent video. It is the 14 % median crime coverage, the 320×240 resolution, the κ = 0.51
annotation agreement, and a shortcut worth 0.698 on its own. We nearly shipped without a
baseline, and it is the baseline that told us where not to spend the remaining effort.

**One method escaped the tie, and only on localisation.** Video-level AUC is flat, but
frame-level AUC is not: `mil_i3d` reaches **0.807** against 0.775–0.791 for the other five —
a bigger gap than any difference between them on any metric. The temporal model, which we
expected to improve localisation because order is exactly what averaging discards, did not
move it at all. MIL is also the only model whose loss never assumes a frame label; it ranks
segments inside a bag. The reading we favour is that *what the model is supervised on*
moved the result and *how it is built* did not.

We cannot prove that, and will not imply it. MIL changed two things at once: the supervision
**and** the features, since it runs on Kinetics-trained I3D while everything else runs on
ImageNet features that never saw motion. Motion features alone could explain a localisation
gain. The experiment that separates them, MIL on our own ResNet-18 features, was specified
and not run. So the defensible claim is narrower: either the supervision or the motion
features, or both, improved localisation — and the architecture-only changes did not.

**The operating point is a business decision.** At the shipped threshold we catch 120 of 140
crime videos and raise 27 false alarms on 150 normal ones: recall 0.857 at precision 0.816.
We weighted recall because in triage a missed incident costs more than an extra clip.

**But precision 0.816 is an artefact of a 48 %-crime test set, and a shopping centre is not
that.** Holding each model's measured operating point fixed and setting crime prevalence to
a plausible 1 %:

| Model | Recall | False alarm rate | Precision @ 1 % | Clips per incident |
|---|---:|---:|---:|---:|
| `cnn_resnet18_binary` | 0.900 | 0.187 | 4.6 % | 21.5 |
| `cnn_efficientnet_b0_binary` *(selected)* | 0.857 | 0.180 | 4.6 % | 21.8 |
| `baseline_logreg` | 0.893 | 0.187 | 4.6 % | 21.7 |
| `cnn_efficientnet_b0_multiclass` | 0.743 | 0.127 | 5.6 % | 17.9 |
| `mil_i3d` | 0.879 | 0.147 | 5.7 % | 17.5 |
| **`cnn_lstm`** | 0.807 | 0.073 | **10.0 %** | **10.0** |

(At our test set's 48 % the selected model's precision is 81.5 %; at 0.1 % it is 0.5 %.)

**This column reorders the models.** On AUC they are indistinguishable; on the number that
decides whether an operator keeps trusting the queue, `cnn_lstm` is more than twice as good
as the model we selected — one real incident per ten clips instead of one per twenty-two —
because its false-alarm rate is a third of everyone else's. **AUC cannot see this**, being
threshold-free while the whole difference lives at the operating point. We are not
retrofitting the rule to pick the winner: it was validation AUC, fixed in advance, and it
chose EfficientNet-B0. But validation AUC was the wrong rule for this product. Had we fixed
it on validation precision at an assumed base rate we would have shipped something
materially better, and that lesson about choosing the metric before the model is worth more
to us than the 0.034 of AUC we decline to claim.

Twenty-two clips per incident sounds damning until it is compared with the alternative: at
roughly half a minute each that is **eleven minutes of review against twelve hours of
unranked footage**. This is the case for selling triage rather than detection — the product
does not have to be precise, it has to be ordered — and it is why false alarms per camera
per day, not AUC, is the headline pilot metric in Section 2.5.

### 5.4 Extension: 14-class classification *(Massimo)*

**Setup.**

- **Model:** the same model as the binary task — EfficientNet-B0 (selected on validation for
  the binary task), same two-stage regime and optimiser, with 14 outputs (Normal plus 13
  crime classes) and cross-entropy loss.
- **Class imbalance:** severe. Normal is about 50 % of the videos; the smallest crime classes
  have 23 to 25 training videos. Two standard remedies were compared on validation — class
  weights in the loss, and a sampler drawing each class equally. Using both would
  over-correct.
- **Early stopping:** on validation macro-F1, the unweighted mean of per-class F1, which
  gives every class equal importance.
- **Video prediction:** the class with the highest average probability across all frames.

Class weights won on validation (best epoch, 16 frames per video: val macro-F1 0.376 → 0.397;
`metrics.json → val_macro_f1_by_balance`). That is the only configuration run on test, once.

**Results.** Test macro-F1 is **0.209** (`metrics.json`). Accuracy is 0.476 — and we do not
present it as a result, because 150 of the 290 test videos are Normal, so a model that always
predicted Normal would score 0.517, better than ours. Table 5.4 gives the per-class figures.
Most crime classes have very few test videos: 2 to 9 for eight of them (Abuse 2, Assault 3),
with 23 at most. Each class's F1 is therefore sensitive to a single video.

**Table 5.4** — 14-class test results per class (EfficientNet-B0, class weights), sorted by
number of test videos (`metrics.json → per_class`).

| Class | Test videos | Recall | F1 |
|---|---:|---:|---:|
| Normal | 150 | 0.73 | 0.78 |
| RoadAccidents | 23 | 0.57 | 0.47 |
| Shooting | 23 | 0.04 | 0.08 |
| Explosion | 21 | 0.14 | 0.24 |
| **Shoplifting** | **21** | **0.00** | **0.00** |
| Burglary | 13 | 0.15 | 0.13 |
| Arson | 9 | 0.33 | 0.25 |
| Arrest | 5 | 0.20 | 0.18 |
| Fighting | 5 | 0.20 | 0.17 |
| Robbery | 5 | 0.20 | 0.05 |
| Stealing | 5 | 0.60 | 0.38 |
| Vandalism | 5 | 0.00 | 0.00 |
| Assault | 3 | 0.33 | 0.20 |
| Abuse | 2 | 0.00 | 0.00 |
| **Macro-F1** | | | **0.209** |

**Which classes are confused, and why.** The model usually recognises that something is
wrong, but not what: only 19 of the 140 test crime videos are classified as Normal, and most
errors confuse one crime with another (`class_predictions.csv`).

- **Shoplifting → Robbery** is the clearest case, and the one that matters most to our
  client: **15 of the 21 Shoplifting videos are predicted as Robbery**. Both happen inside
  shops, at counters, with people handling goods. The difference — taking something quietly
  against taking it with a threat — is an action over time, which a single frame cannot show.
- **Normal → RoadAccidents (11) and Robbery (9):** street scenes with traffic and shop
  interiors also appear in normal footage.

Collapsed back to a crime/normal score of 1 − P(Normal), the 14-class model still reaches
test ROC-AUC 0.897 [0.858–0.931], close to the binary EfficientNet-B0's 0.909. So the
extension does not cost us detection; it simply fails to name the crime. The prototype ships
the binary model.

**Validation–test discrepancy.** Macro-F1 falls from 0.367 on validation, scoring all frames
(`metrics.json → val_macro_f1`), to 0.209 on test. Part of this is a class-distribution
difference between the splits: Shooting has 4 validation videos against 23 test videos, and
the model identifies only 1 of those 23. The rest is estimation noise from the small number
of videos per class. Naming the specific crime is a stretch of this task and is not solved by
a frame-level model; a temporal model, more videos per class, or a two-stage design — detect
first, then classify only the detected segments — would be the logical follow-up.

### 5.5 Error analysis *(Carla)*

In this part we look at where the models go wrong on the test set. Because all the thresholds were fixed
on validation beforehand, the test videos are only described here and nothing is chosen with them. We
focus on EfficientNet-B0 (it had the best validation AUC and it is the model behind the app) and then
check whether the other five models make the same mistakes.

**Overall.** EfficientNet-B0 catches 120 of the 140 test crimes, misses 20 and raises 27 false alarms
on the 150 normal videos. For an operator, about 1 in 5 normal clips would still end up in the review
queue. Not every model balances this in the same way. The temporal model (CNN-LSTM) raises the fewest false alarms (11)
but misses 27 crimes, whereas ResNet-18 catches the most (126) and pays for it with 28 false alarms.

**Which crimes are missed.** If we only count the classes with enough test videos, Shoplifting (16 of
21 caught) and RoadAccidents (18 of 23) are the ones missed most often (Figure 5.2). In the EDA these
two already had the shortest crimes (median 5.7 s and 3.0 s). Arrest and Robbery look even worse (3 of
5). With five videos per class, though, one video more or less moves the recall by 20 points, which is
too much to trust. Shoplifting is the case we worry about most, because it is the main one in a
shopping centre and about 1 in 4 of those videos gets no alert. Our first idea was that the missed
videos would be the ones where the crime is only a small part of the footage. It turned out the crime
share is almost the same for caught and missed crimes (median 14.5 % vs 13.0 %). We think it has more
to do with what the crime looks like. A shoplifting clip, for example, looks a lot like normal shopping.

**What causes false alarms.** From the EDA we had three warnings. Length is the one that shows up most
clearly. In the longest quarter of normal videos (from 2 minutes to 1 hour) 28.9 % become false alarms,
against 8.1 % to 18.9 % in the other quarters and five of our six models show this. MIL is the
exception (10.5 % vs 16.1 %). We believe this comes from its ranking loss, since during training it
pushes down the highest-scoring segment of every normal video. With only 4 of 38 videos, we can't be
completely sure. Night footage behaves as we feared (2 of 4 black-and-white and 4 of 8 dark normal videos
are flagged, against 17.1 % and 16.2 % of the rest). Still, there are so few of these videos in test
that we don't draw a conclusion from them. The last warning was the shortcut risk of Section 3.5. Inside
the colour videos the model reaches an AUC of 0.906 and inside the black-and-white ones 0.806. Both
are well above the 0.70 that camera properties alone reached, so the model is doing more than
recognising the type of camera.

**Pointing to the moment.** An operator needs to know *when* to look, not only *which* video. For
EfficientNet-B0, the top segment of a crime video falls inside the crime 42.1 % of the time. A random
segment would get 32.1 %. MIL is the best at this (48.6 %), which we expected because it is the only
model trained to find the most suspicious part of each video. Something we found interesting is that
the top segment lands inside the crime even more often in the missed crimes (45.0 %). In other words,
the model often reacts at the right moment and that reaction gets lost once all the segments are
averaged into one video score. Two examples are in Figure 5.3. In a caught Explosion video the score
stays close to 1 from start to end, not only during the explosion. The missed Shoplifting video is the
opposite (the score stays close to 0 even during the 4 seconds of the crime).

**Comparison with Sultani et al. (2018).** The paper that introduced UCF-Crime does not report a
video-level AUC, so we can only compare two numbers on the same 290 test videos. In frame-level AUC all
six of our models are higher than theirs (77.5 % to 80.7 %, against 75.41 %). The fairest comparison is
with our MIL because it follows the same method. It reaches 80.7 %, which is 5.3 points more. For false
alarms at a 0.5 threshold their method is a bit better (1.9 % against 3.1 % for our MIL). A big part of
our gain probably comes from the better features (I3D, published by Tian et al. (2021), instead of C3D).
But we also changed the frame rate, the segments and the amount of training data. Since we changed
everything at once, we cannot tell how much each part helped. Keeping in mind that it's not an exact
comparison, we are in the same range as the original paper and a bit better at finding the moment of
the crime.

**What it means for the product.** On paper MIL would be the better fit, since it points to the moment
more often and handles long videos better. It reads I3D features, however. We only have those
because we downloaded them for UCF-Crime (we can't compute them yet for a new clip). That is why the
app uses EfficientNet-B0. The app doesn't show which crime it is either. Only the 14-class model tries
to name the crime. Although it detects crime almost as well as the binary models (ROC-AUC 0.897),
it gets the type right far less often (macro-F1 0.209 and 0 for Shoplifting, where 15 of its 21 test
videos were labelled Robbery). For an operator a wrong label would be more misleading than no label at
all. Whichever model is used, a person still has to check every flagged clip and take the timeline as a
hint of where to look, not as the exact moment.

<p style="text-align:center;margin:6pt 0 2pt"><img src="../results/figures/err_recall_by_class.png" style="height:5.6cm;max-width:100%"></p>

<p style="text-align:center;font-size:9pt;margin:0 0 6pt"><strong>Figure 5.2.</strong> Recall per crime class of EfficientNet-B0 on the test set (number of test videos in brackets).</p>

<p style="text-align:center;margin:6pt 0 2pt"><img src="../results/figures/err_timeline_caught.png" style="height:4.0cm;max-width:49%"><img src="../results/figures/err_timeline_missed.png" style="height:4.0cm;max-width:49%"></p>

<p style="text-align:center;font-size:9pt;margin:0 0 6pt"><strong>Figure 5.3.</strong> Segment scores over time for the caught crime with the highest score (Explosion004, left) and the missed crime with the lowest score (Shoplifting033, right). The shaded area is the annotated crime.</p>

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

<p style="text-align:center;margin:6pt 0 2pt"><img src="../results/figures/app_ranking.png" style="height:5.4cm;max-width:100%"></p>

<p style="text-align:center;font-size:9pt;margin:0 0 6pt"><strong>Figure 6.1.</strong> The prototype ranking view: clips ordered by crime probability, with the per-segment timeline. Every displayed frame is pixelated.</p>

## 7. Responsible AI

*We are not lawyers. This section states our design decisions and the rules we believe
apply to them.*

### 7.1 Position under the EU AI Act

Regulation (EU) 2024/1689 prohibits a specific list of practices in Article 5, applicable
since 2 February 2025. **We do none of them.** No real-time remote biometric
identification: we never identify anyone, store no templates, keep no watchlists. No
emotion recognition, and no biometric categorisation: we output one score per 8-second
segment. And we never assess whether an *individual* will offend — the system has no
concept of a person, no identity and no linkage across clips. Predictive policing predicts
a *person* will offend; we detect that an *event* resembling a crime appears in a
*recording*.

Annex III point 6 covers law-enforcement uses; as built, CrimeWatch is a private retail
tool performing none of them. Article 6(3) further exempts systems performing a
preparatory task, or detecting patterns without replacing or influencing a human
assessment — which is what a review queue is. Two caveats rather than gloss: the exemption
never applies to profiling of natural persons, and "without influencing" depends on
operators not deferring to the queue in practice.

Regulation (EU) 2026/1744, the Digital Omnibus on AI, entered into force 27 July 2026 and
moved Annex III high-risk obligations to **2 December 2027**. Article 5 is unaffected.

**Our proposal originally included alerting police automatically. We decided against it.**
It moves the system toward the law-enforcement high-risk domain, weakens the
preparatory-task argument, and transfers the cost of a false positive onto a member of the
public: an error inside a control room costs an operator ninety seconds, while one that
summons police to a shopper costs that person considerably more.

### 7.2 GDPR and Spanish CCTV rules

Under EDPB Guidelines 3/2019, video footage is **not** Article 9 biometric data merely
because a face is visible; it becomes so only when processed *for the purpose of uniquely
identifying* someone (paras. 74–76). We perform no identification and store no templates,
so footage remains ordinary personal data under the centre's existing lawful basis.

The design supports data minimisation concretely: blurring runs on every frame rendered
anywhere and irreversible blurring **counts as erasure** (para. 103); clips are processed
in a temporary folder deleted after scoring (paras. 120–121); the operator sees scores and
a timeline, with footage only for the flagged segment (para. 24); we add no cameras,
processing feeds the centre already runs (paras. 24–25).

In Spain, Article 22 of Ley Orgánica 3/2018 requires images to be deleted within a
**maximum of one month**, except where kept to evidence offences, which go to the competent
authority within **72 hours**. CrimeWatch must not become a reason to retain footage
longer: our cached features derive from frames the centre already holds, so the system
inherits the centre's retention policy.

**Triage is itself data minimisation.** An operator scrubbing three hours of footage has
viewed three hours of other people's days; a queue surfacing four minutes means fewer
people's images are seen by a human at all.

### 7.3 Dataset bias

The paper does not specifically state where any footage was filmed, and the authors searched in multiple languages, so geographic origin and demographic composition are undocumented and unmeasurable from the data we hold. We can't audit a bias that we can't see, and we say so instead of guessing.

What we can measure is worse in one respect: **crime** videos here are systematically different footage. They're less sharp, and they're five times more often black and white. Image properties alone separate the classes at AUC 0.698. A system firing partly on image quality concentrates attention on particular cameras, hours and areas of a centre, and therefore on whoever ends up being there — a disparate-impact risk arising from a measurable property of the data, and one that **stays checkable in deployment where demographics do not**.

Independent **re-annotation** of UCF-Crime found the lowest inter-annotator agreement of three datasets studied (**Fleiss' κ = 0.51**), with Stealing, Shoplifting and Burglary relabelled Normal by 30 % or more of annotators (**Liu** et al., 2025).

Section 5.5 tests the shortcut directly: within colour videos the selected model reaches AUC 0.906 and within black-and-white footage 0.806, both well clear of 0.70. So the camera is not the main thing the model is using — but it is not nothing either.

### 7.4 Risks and mitigations

**False positives.** 27 of 150 **normal videos** are flagged. The error analysis (Section 5.5) finds they concentrate on the **longest** normal videos — 28.9 % of the longest quarter against 8.1–18.9 % elsewhere — not on the dark footage the 0.698 shortcut predicted, where there are too few test videos to conclude either way. The burden still falls unevenly across cameras and shifts. **In deployment, where crime is a tiny fraction of footage, most alarms would be false even at this accuracy.** *Mitigation:* a human reviews every flag, no automated consequence follows, no identity is attached, and false alarms per camera per day is a headline pilot metric.

**Automation bias.** If operators stop watching unflagged footage, our recall becomes the **system's**, and we miss 20 of 140 crime videos. *Mitigation:* a **queue** rather than a verdict, score and timeline shown, and training that unflagged is not cleared.

**Claim exceeding evidence.** In the 14-class model Shoplifting, Abuse and Vandalism recall 0.000, against RoadAccidents 0.565, and the binary model misses about 1 in 4 shoplifting videos. This detects large incidents that are visible, near the inverse of a centre's daily risk. *Mitigation:* sold for violent and large-scale incidents, not general crime detection, until in-store data exists.

**Misuse, drift and opacity.** No identification capability exists to repurpose. Blurring is a code dependency, not a setting. Staff monitoring is out of scope. New layouts and crowd patterns degrade performance quietly, so re-evaluation is scheduled rather than assumed. The timeline is both the explanation and its limit: we point at *when*, not *why*.

**A fairness check we cannot run.** We hold no demographic attributes and will not infer any, so we cannot measure whether error rates differ across groups. A pilot must log false alarms per camera per hour and stop if they cluster.

## 8. Conclusions and next steps

We set out to turn an academic benchmark into a triage tool for a named commercial user, and it works. Our selected model reaches test ROC-AUC **0.909** (95 % CI 0.875–0.940). It catches 120 of 140 **crime** videos and clearly beats the 0.698 an image-quality shortcut achieves on its own. We have a working prototype that demonstrates the workflow with privacy enforced in code.

The comparison is the finding, not the headline number. Six models across five families land between 0.897 and 0.943, with every **confidence** interval overlapping, and a logistic regression on frozen ImageNet features sits among them at 0.921. Architecture does not move the result here. The 14 % **median** crime coverage, the **320 × 240** footage, the κ = 0.51 label agreement and the 0.698 shortcut do. **We would not have known that without the baseline**, and we nearly shipped without one. The one exception points in a certain direction: MIL is the only model that improved localisation, at frame AUC 0.807, and the only model not supervised on frame labels.

What the numbers don't support: we can't name a best model, since validation and test disagree and the intervals overlap. We cannot claim to identify which crime is occurring — macro-F1 0.209, three classes at zero — though the binary model does flag 76 % of shoplifting videos. We can't attribute MIL's gain to supervision alone, since it also changed features. And the model that localises best is one our prototype cannot run. We make no claim about theft reduction.

- Our next steps are to fix the data rather than the model, with higher-resolution in-store footage and frame-level shoplifting labels; to push on supervision rather than backbones, through attention-based MIL pooling, MIL on our own features, and training against the temporal annotations we currently only evaluate on; to choose the selection metric before the model, since validation precision at a realistic base rate would have picked a materially better product; to attack the shortcut directly by stratifying evaluation across day and night; and to run a three-month pilot scoped to the incidents we actually detect.

## 9. Contribution table

*From `git log --all` and the ownership list in `CLAUDE.md`; each member confirmed their own
row. Commit counts are omitted — two commits delivered the evaluation module every number
here passes through. Work outside git (cluster runs, debugging, review) is included.*

| Member | Contribution | Main files |
|---|---|---|
| **Santiago Landínez** *(coord.)* | Project plan and work split; repository, package, environment, CI. Dataset download and verification on the cluster; the data pipeline and SLURM jobs; ran the team's training runs. Streamlit prototype; reproducibility check; pipeline and prototype sections | `frames.py`, `features.py`, `app/`, `scripts/` |
| **Carla Palmes** | Face blurring; shared plotting style; the full EDA including the shortcut check; error analysis across all six models; Data and error-analysis sections | `privacy.py`, `viz.py`, `eda.py` |
| **Massimo Vitale** | The datasets every model uses; the frame-level CNN, two-stage fine-tuning and two ablations; the 14-class extension; sections 4.3, 4.4 and 5.4 | `datasets.py`, `models/cnn.py`, `train_cnn.py` |
| **Federico Mendez** | Splits with leakage checks; the evaluation module every result passes through; the frozen-feature baseline; the weak-label MIL model | `splits.py`, `metrics.py`, `models/mil.py` |
| **Sofia Paparo** | Temporal models — CNN-LSTM and Transformer encoder, chosen by an eight-configuration validation search — and R(2+1)D-18 | `models/temporal.py` |
| **Hamza Almadi** | Report structure, page budget and assembly; business case and unit economics; Responsible AI; results summary; slides and timings; Q&A preparation | `docs/`, `results/summary.md` |

## 10. Declaration of AI-assistant use

We used AI assistants throughout this project, primarily **Claude Code** in VS Code for
implementation and **Claude** for research, review and drafting. A shared `CLAUDE.md` at the
repository root set the same rules for all six of our sessions: file ownership, the
no-leakage data rules, the results format every model writes through, and an explicit
instruction never to invent results, numbers or citations, and to say plainly when something
had not been run.

Each member used it on the files and sections listed against their name in Section 9, and
nowhere else.

Every member wrote or directed the code for their own files, read the diff before committing
it, and can explain it in the oral examination. The package carries 283 automated tests, all
run by us; the training runs were executed by us on the IE cluster; and every number in this
report was read from a file in `results/`, not from an assistant. External sources were
opened and checked by a member of the team before being cited.

Three things we corrected rather than accepted are worth recording, because they are the
reason we treat assistant output as a draft. We dropped a widely cited statistic about CCTV
operator attention after failing to trace it to its original source, and three figures in
the business case are marked "no source found" rather than estimated. We caught an assistant
reporting the model with the best *test* score instead of the one our protocol selects on
validation — selection on test, which the protocol in Section 4.1 exists to prevent. And we
caught it conflating the binary model's 76 % recall on Shoplifting videos with the 14-class
model's F1 of 0.000 on the same class, two different models and two different claims.

## References

<div style="font-size:8.8pt;line-height:1.08">

- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A
  large-scale hierarchical image database. *CVPR*.
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts.
  *ICLR*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning
  library. *NeurIPS*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12,
  2825–2830.
- Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos. *CVPR*.
- Donald, C., Donald, F., & Thatcher, A. (2015). Work exposure and vigilance decrements in closed circuit television surveillance. *Applied Ergonomics*, 47, 220–228.
- Liu, Y., Wu, Z., Li, Y., & Yang, Y. (2025). Rethinking Metrics and Benchmarks of Video Anomaly Detection. arXiv:2505.19022.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*. Weights: torchvision `IMAGENET1K_V1`.
- Carreira, J., & Zisserman, A. (2017). Quo Vadis, Action Recognition? A New Model and the
  Kinetics Dataset. *CVPR*. (I3D.)
- Tian, Y., Pang, G., Chen, Y., Singh, R., Verjans, J. W., & Carneiro, G. (2021).
  Weakly-supervised Video Anomaly Detection with Robust Temporal Feature Magnitude Learning.
  *ICCV*. (Source of the public I3D features for UCF-Crime.)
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

</div>
