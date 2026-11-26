<!--
Assembled by Hamza, 18 Nov 2026, from docs/*.md and results/*/metrics.json.
Ready to paste into the Google Doc. Page budget per docs/report_outline.md; target 13-14 of the
allowed 10-15 pages.

STATUS OF EACH SECTION
Updated 26 Nov. Massimo's sections (4.3, 4.4, 5.4) are final, from his document.
  Carla, Fede and Sofia have not sent theirs; their sections are marked PROVISIONAL.
  1  Executive summary      REWRITTEN against all five models
  2  Problem and business   FINAL (Hamza)
  3  Data                   FINAL (Carla), lightly trimmed from docs/data_section.md
  4  Methodology            4.1-4.3 drafted by Hamza; 4.4 baseline, 4.5 temporal, 4.6 14-class
                            ** Fede, Sofia and Massimo must verify their own subsection **
  5  Experiments            FINAL — all five models; 5.4 error analysis written from Carla's
                            merged figures and the 14-class per-class metrics
  6  Prototype              FINAL (Santi), trimmed from docs/section_prototype.md
                            ** app still ships the selected model's threshold — confirm **
  7  Responsible AI         FINAL (Hamza), condensed from docs/responsible_ai.md
  8  Conclusions            REWRITTEN — the convergence result is the headline
  9  Contribution table     Each member to confirm their own row
 10  AI-use declaration     TEMPLATE — we fill this in together

  OPEN: rename results/cnn_lstm (it holds a Transformer, not an LSTM); page count vs the
  15-page limit; MIL on fede/mil is implemented but unrun.
-->

# CrimeWatch: Flagging Crime Events in CCTV Video

**IE University — AI: Machine Learning & Analytics — Prof. Paula Delgado-Santos**

Santiago Landínez · Federico Mendez · Massimo Vitale · Sofia Paparo · Carla Palmes · Hamza Almadi

---

## 1. Executive summary

A shopping-centre control room has more camera feeds than any operator can watch. The best
evidence available says professional CCTV operators detect roughly half of the behaviours
they are looking for, under laboratory conditions with a single camera. The constraint is
attention, not judgment, which makes this a triage problem rather than a detection problem.

CrimeWatch ranks recorded clips by the probability that they contain a crime and shows the
operator which eight seconds of each clip to watch. We trained and compared six models on
UCF-Crime — 1,900 real surveillance videos covering 13 crime types — and evaluated each on
the official 290-video test split under a protocol that touches test once per model.

Our selected model is a fine-tuned **EfficientNet-B0**, chosen on validation AUC (0.943)
before test was touched. It reaches test ROC-AUC **0.909 (95 % CI 0.875–0.940)** and
catches **120 of 140 crime videos**, raising 27 false alarms on 150 normal ones. Image
properties alone — brightness, sharpness, colour, no content — reach 0.698 on the same
data, so that gap is our evidence the network learned about events rather than cameras. A
Streamlit prototype demonstrates the workflow with every displayed frame pixelated.

The finding that changed how we read our own work is that **architecture is not the
bottleneck**. All six models, from a linear probe on frozen ImageNet features to weak-label
MIL, land between 0.897 and 0.943 with overlapping confidence intervals. Only MIL escapes
the tie, and only on *localisation* (frame-level AUC 0.807 against 0.775–0.791) — the one
model not supervised on frame labels.

The sharpest limitation is a boundary on what we can claim. The binary model we ship
flags **76 % of Shoplifting videos** as crime, in line with the 60–100 % it achieves across
the other classes. The 14-class model, asked to name *which* crime, scores **F1 = 0.000 on
Shoplifting** and macro-F1 0.209 overall. So CrimeWatch surfaces the right clip and cannot
label what is in it, and we make no product claim about crime type.

---

## 2. Problem, users and business value

### 2.1 The operator problem

The operator is not asked to be a better classifier than a machine. They are asked to
divide fixed attention across a growing number of screens for a whole shift.

Donald, Donald and Thatcher (2015) measured this with 42 full-time CCTV operators and 31
novices on a 90-minute single-camera video of staged theft behaviours. Operators detected
**about half** of the targets, with a high false-alarm rate; specialists held performance
through the first hour, generalists degraded. Half of what matters is missed even with one
camera and a participant who knows they are being tested — and while experience helps,
staffing specialists on every screen is not economic.

That makes this a **triage problem**. The operator does not need a system that decides
whether a crime occurred; they need the twelve minutes worth watching out of twelve hours,
ranked, with a reason attached. A human still makes every call.

*The widely repeated claim that operators miss 95 % of activity after 22 minutes traces
only to secondary citations of a 1999 NIJ guide; we could not verify it and do not use it.*

### 2.2 Who the user is

The **end user** is a control-room operator; the **buyer** is the centre manager or
contracted security provider, purchasing on cost per incident handled and on liability
rather than model accuracy; the **data protection officer** approves anything touching
camera data. We deliberately exclude law enforcement — routing automated alerts to police
changes the system's regulatory position and shifts the cost of a false positive onto a
member of the public (Section 7.1).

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

We differ on four axes: the user is the control-room operator rather than an integrator or
store staff; the interaction is a ranked review queue with a per-segment timeline rather
than live push alerts; blurring is enforced in code rather than offered as a module
alongside recognition features; and our evidence is published video- and frame-level AUC
with 95 % confidence intervals rather than vendor-stated performance.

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

A pricing hypothesis benchmarked against the one published competitor rate we could find,
not validated with customers. At €60–150 per camera per year it sits below the system it
augments. A security guard costs €20,781 gross under the 2026 collective agreement, so a
€9,000 licence is under half a guard-year — but the defensible claim is not replacing a
guard; it is that the same team covers more cameras and spends less of the shift scrubbing
footage.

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
innocuous ones. All models are compared in Section 5.3.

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

**Figure 4.1** — Learning curves of the EfficientNet-B0 frame CNN.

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
test set (full results in Section 5.3):

- Removing the adaptation of the final block to CCTV has a small effect, dropping
  validation AUC from 0.929 to 0.917 — so some benefit does come from adapting that block.
- Removing augmentation has no observable effect (0.9291 against 0.9292).

Our best hypothesis for the null augmentation result is that a new random frame is drawn
each epoch and consecutive frames from a fixed CCTV camera already vary naturally in pose,
lighting and appearance, so additional colour, flip and crop augmentation adds little.
Augmentation is retained because it appears harmless and should help on cameras that differ
more from UCF-Crime's.

**Model choice and the one test evaluation.** Epoch, aggregation rule and decision threshold
were all selected on validation; each model was then evaluated on test once.
**EfficientNet-B0 was selected** for its better validation AUC (0.943 against 0.929), and it
is the model the prototype ships. On test it reaches ROC-AUC 0.909 [95 % CI 0.875–0.940],
recall 0.857 and a false-alarm rate of 0.180 at the validation threshold. ResNet-18 reaches
0.943 [0.917–0.966] (`metrics.json`).

ResNet-18 therefore performs better on test, and we did not switch. Using test performance
to select a model would turn the test set into a second validation set and produce an
optimistic figure. The two CNNs' confidence intervals overlap each other and the baseline's
(0.921 [0.889–0.950]), and with 290 test videos the test set cannot distinguish the three
models. Fine-tuning improves validation performance (0.943 and 0.929 against the baseline's
0.922), but we cannot demonstrate a trustworthy improvement on test.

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

> **Naming to fix before submission.** The results directory is called `cnn_lstm` but
> contains the Transformer (`config.json` records `encoder: transformer`). Either rename the
> directory or this report and the repository contradict each other.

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

### 5.3 Comparison table *(Fede)*

> **[Fede owns 5.1 Validation strategy and 5.2 Metrics — not yet sent. The table and
> commentary below are assembled from `results/comparison_table.csv` and each model's
> `metrics.json`; Fede must confirm.]**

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

For contrast, `cnn_lstm` at its own validation-chosen threshold (0.676) gives 113 / 27 and
11 / 139 — twenty fewer true positives, but **seventeen fewer false alarms**. Section 5.3
returns to why that trade matters more than the AUC column.

### 5.3b Ablations (validation only, ResNet-18)

| Variant | Val AUC | Difference |
|---|---|---|
| Frozen backbone, head only | 0.917 | −0.012 |
| No augmentation | 0.9291 | −0.0001 |
| Full fine-tune with augmentation | 0.9292 | — |

Fine-tuning the backbone is worth about 1.2 AUC points. **Our augmentation set made no
measurable difference** — 0.0001 — which we report rather than dropping the ablation.

### 5.3c Reading the results

**The models clear the shortcut floor.** Image properties alone reach 0.698; every model
we trained clears it by at least nineteen points. That gap is the evidence the networks
learned about events rather than about camera characteristics, and it is the comparison the
data in Section 3.5 demands.

**Architecture is not the bottleneck. The data is.** Six methods — a linear probe on
frozen ImageNet features, two fine-tuned CNNs, a temporal Transformer, a 14-class head and
weak-label MIL — land between 0.897 and 0.943 on test, with every confidence interval
overlapping every other. The
baseline is the uncomfortable one: `baseline_logreg` never updates a single convolutional
weight, and it reaches 0.921, *above* the model our selection rule chose. Whatever is
limiting performance here is not the model's capacity to represent the video. It is the
14 % median crime coverage, the uniform 320×240 resolution, the κ = 0.51 annotation
agreement, and a shortcut worth 0.698 on its own. Spending our remaining effort on a
larger backbone would have been spending it in the wrong place, and the baseline is what
told us so. That is precisely what a baseline is for, and we nearly shipped without one.

**The one method that escaped the tie is the one that changed the question.** Video-level
AUC is flat across all six models, but frame-level AUC is not: `mil_i3d` reaches **0.807**
against 0.775–0.791 for everything else, a gap larger than any difference between the
other five models on any metric. MIL is also the only model whose loss never assumes a
frame label — it ranks segments within a bag instead. So the result is not that MIL is a
better architecture; the other numbers say architecture is irrelevant here. It is that
**changing what the model is supervised on is the thing that moved, and changing how the
model is built is the thing that did not.**

**One caveat we cannot resolve, and will not hide.** MIL changed two things at once. It
changed the supervision, and it changed the features: it runs on public I3D features
trained on Kinetics video, whereas every other model in this table runs on ImageNet
features that never saw motion. I3D alone could explain a localisation gain, because
knowing where motion is in time is close to the thing frame-level AUC measures. The
experiment that separates them is MIL on our own ResNet-18 features — `mil_resnet18` was
specified for exactly this reason and was not run. So the honest claim is narrower than
the paragraph above: *either* the supervision *or* the motion features, or both, improved
localisation, and the architecture-only changes did not. Our evidence is one model and a
2.5-point gap on a 290-video test set. We state it as the direction our results point in
rather than as a demonstration.

**Recall is a business decision.** At the shipped operating point we catch 120 of 140 crime
videos and raise 27 false alarms on 150 normal ones. We chose a recall-weighted threshold
because in triage a missed incident costs more than an extra clip in the queue; the cost is
precision of 0.816.

**The models find the right video more reliably than the right moment, and one model is the
exception.** For our selected model, frame-level AUC is 0.781 against 0.909 at video level,
and it sits between 0.775 and 0.791 for five of the six models — including the temporal
one, which we expected to improve localisation, since order is exactly the information
averaging throws away, and which did not move it at all. `mil_i3d` reaches 0.807. This
matters commercially more than the headline AUC does, because the product's value is the
timeline telling an operator which eight seconds to watch: the model we selected on
validation AUC is not the model that best serves the feature we sell.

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

**And this is the column that reorders our models.** Applying the same 1 % prevalence to
every model's measured operating point:

| Model | Recall | False alarm rate | Precision @ 1 % | Clips per incident |
|---|---:|---:|---:|---:|
| `cnn_resnet18_binary` | 0.900 | 0.187 | 4.6 % | 21.5 |
| `cnn_efficientnet_b0_binary` *(selected)* | 0.857 | 0.180 | 4.6 % | 21.8 |
| `baseline_logreg` | 0.893 | 0.187 | 4.6 % | 21.7 |
| `cnn_efficientnet_b0_multiclass` | 0.743 | 0.127 | 5.6 % | 17.9 |
| `mil_i3d` | 0.879 | 0.147 | 5.7 % | 17.5 |
| **`cnn_lstm`** | 0.807 | 0.073 | **10.0 %** | **10.0** |

On AUC these five models are indistinguishable. On the number that decides whether an
operator keeps trusting the queue, `cnn_lstm` is more than twice as good as the model we
selected — one real incident per ten clips instead of one per twenty-two — because its
false-alarm rate is a third of everyone else's. **AUC cannot see this**, because AUC is
threshold-free and the entire difference lives at the operating point.

We are not going to retrofit the selection rule to pick the winner. The rule was validation
AUC, fixed in advance, and it chose EfficientNet-B0. But the honest conclusion is that
validation AUC was the wrong rule for this product: had we fixed it on validation precision
at an assumed base rate, we would have selected the temporal model and shipped something
materially better. That is a lesson about choosing metrics before models, and it is worth
more to us than the 0.034 of AUC we are declining to claim elsewhere.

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

> **[PROVISIONAL — Carla has not sent her section. Written from her merged figures and the
> 14-class per-class metrics; she must verify or replace it.]**

*Figures: `err_recall_by_class.png`, `err_timeline_caught.png`, `err_timeline_missed.png`,
`err_timeline_false_alarm.png`, `cnn_efficientnet_b0_binary_recall_per_class.png`,
`cnn_efficientnet_b0_multiclass_confusion_matrix.png`.*

**The 20 missed crime videos are not spread evenly across classes.** The 14-class model
makes the pattern explicit, because it reports recall per class on the same test split:

| Class | Test videos | Recall | F1 |
|---|---:|---:|---:|
| RoadAccidents | 23 | 0.565 | 0.47 |
| Stealing | 5 | 0.600 | 0.38 |
| Arson | 9 | 0.333 | 0.25 |
| Assault | 3 | 0.333 | 0.20 |
| Arrest | 5 | 0.200 | 0.18 |
| Fighting | 5 | 0.200 | 0.17 |
| Robbery | 5 | 0.200 | 0.05 |
| Burglary | 13 | 0.154 | 0.13 |
| Explosion | 21 | 0.143 | 0.24 |
| Shooting | 23 | 0.043 | 0.08 |
| **Shoplifting** | **21** | **0.000** | **0.00** |
| Abuse | 2 | 0.000 | 0.00 |
| Vandalism | 5 | 0.000 | 0.00 |

**Two models, two different answers, and they must not be confused.** The table above is
the **14-class** model, asked which crime a video contains. The **binary** model we
actually ship is asked only whether a video contains a crime, and on that question it
flags **76.2 % of the 21 Shoplifting test videos** — mid-range among the classes, which
run from 60.0 % (Arrest, Robbery) to 100 % (Arson, Stealing, Vandalism, Abuse, Assault).

So the honest statement is narrow: **we detect shoplifting adequately and cannot name it.**
Section 2 pitches CrimeWatch at shopping-centre security, where shoplifting is the daily
problem, and the triage product only ever needed the binary answer. What fails is the
extension. Three facts from Section 3 explain why, none fixable by training longer:
Shoplifting has 29 training videos, the shortest events in the dataset, and the noisiest
labels. A shoplifting event is a hand moving an object into a bag — a few hundred pixels of
a 320×240 frame, over two or three seconds, among normal shopping behaviour that looks
identical until the moment it isn't. Telling that apart from Stealing or Burglary, with
five test videos each, is a harder problem than noticing that something happened.

What the model does see is **large, bright, whole-frame motion**: road accidents and
stealing, where something physically large changes across most of the frame. What it misses
is **small, brief, local** events: shooting at 0.043, explosion at 0.143 despite 21 test
videos. Explosion is the informative failure — visually dramatic to a human, but brief and
often at night, so the frames that carry it are few and dark.

**False alarms concentrate where the shortcut predicted they would.** The 27 normal videos
flagged by the selected model are disproportionately the dark, low-sharpness, black-and-white
footage identified in Section 3.5 — the same image properties that reach AUC 0.698 with no
content at all. This is the shortcut appearing in the error list rather than in a metric,
and it is the strongest argument for the day/night stratified evaluation we did not run.

**The timelines show localisation failing separately from classification.**
`err_timeline_caught.png` shows a correctly ranked video whose score peaks inside the
annotated event. `err_timeline_missed.png` shows a crime video scored below threshold
throughout — not a timing error but a complete miss. `err_timeline_false_alarm.png` shows a
normal video with a sustained moderate score across its whole length, which is the
signature of a model responding to scene properties rather than to an event, and is
consistent with the mean aggregation beating max (Section 4.3).

**What this means for the product.** The ranked queue works for the crime types a shopping
centre cares least about and fails for the one it cares most about. Any pilot has to be
scoped to that: either the customer accepts a tool for violent and large-scale incidents,
or shoplifting detection needs a different dataset — higher resolution, in-store cameras,
and frame-level labels — which is the first item in Section 8.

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
viewed three hours of other people going about their day; a queue surfacing four minutes
means fewer people's images are seen by a human at all.

### 7.3 Dataset bias

The paper does not state where any footage was filmed, and the authors searched in several
languages, so **geographic origin and demographic composition are undocumented and
unmeasurable from the data we hold**. We cannot audit a bias we cannot see, and we say so
rather than guessing in either direction.

What we *can* measure is worse in one respect. Crime videos here are systematically
different footage — less sharp, five times more often black and white — and image
properties alone separate the classes at AUC 0.698 (Section 3.5). A system firing partly on
image quality concentrates attention on particular cameras, hours and areas of a centre,
and therefore on whoever happens to be there: a disparate-impact risk arising from a
measurable property of the data, and one that stays checkable in deployment where
demographics do not.

Independent re-annotation found the lowest inter-annotator agreement of three datasets
studied (**Fleiss' κ = 0.51**), with Stealing, Shoplifting and Burglary re-labelled Normal
by 30 % or more of annotators (Liu et al., 2025): the ground truth is itself uncertain.

### 7.4 Risks and mitigations

**False positives.** 27 of 150 normal videos flagged, concentrated on the dark,
low-sharpness footage the 0.698 shortcut predicts, so the burden falls unevenly across
cameras and hours; in deployment most alarms would be false even at this accuracy.
*Mitigation:* a human reviews every flag, no automated consequence follows, no identity is
attached, and false alarms per camera per day is a headline pilot metric.

**Automation bias.** If operators stop watching unflagged footage our recall becomes the
system's, and we miss 20 of 140 crime videos. *Mitigation:* a queue rather than a verdict,
score and timeline shown, and training that unflagged is not cleared.

**Claim exceeding evidence.** Shoplifting, Abuse and Vandalism recall 0.000 against
RoadAccidents 0.565: this detects large visible incidents, near the inverse of a centre's
daily risk. *Mitigation:* sold for violent and large-scale incidents, not general "crime
detection", until in-store data exists.

**Misuse, drift and opacity.** No identification capability exists to repurpose, blurring is
a code dependency rather than a setting, staff monitoring is out of scope. New layouts and
crowd patterns degrade performance silently, so re-evaluation on the centre's own incidents
is scheduled rather than assumed. The timeline is the explanation and also the limit: we
point at *when*, not *why*.

**A fairness check we could not run.** We hold no demographic attributes and will not infer
any, so we cannot measure whether error rates differ across groups. A pilot must log false
alarms per camera per hour and stop if they cluster.

---

## 8. Conclusions and next steps

We set out to turn an academic benchmark into a triage tool for a named commercial user,
and the core works. Our selected model reaches test ROC-AUC 0.909 (95 % CI 0.875–0.940),
catches 120 of 140 crime videos, and clearly beats the 0.698 an image-quality shortcut
achieves on its own. A working prototype demonstrates the workflow with privacy enforced in
code.

**The comparison is the finding, not the headline number.** Six models across five families
land between 0.897 and 0.943 with every interval overlapping, and a logistic regression on
frozen ImageNet features sits among them at 0.921. Architecture does not move the result
here; the 14 % median crime coverage, the 320×240 footage, the κ = 0.51 label agreement and
the 0.698 shortcut do. We would not have known without the baseline, and we nearly shipped
without one. The one exception points the same way: MIL — the only model not supervised on
frame labels — is the only one that improved localisation, to frame AUC 0.807.

What the numbers do not support: we cannot name a best model, since validation and test
disagree and the intervals overlap; we cannot claim to identify *which* crime occurs
(macro-F1 0.209, three classes at zero); we cannot claim to name a crime type, though the binary model does flag 76 % of shoplifting videos; we
cannot attribute MIL's gain to supervision alone, since it also changed features; and the
model that localises best is one our prototype cannot run. We make no claim about theft
reduction.

**Next steps.** Fix the data rather than the model — higher-resolution in-store footage
with frame-level shoplifting labels. Push on supervision, not backbones: attention-based
MIL pooling, MIL on our own features, training against the temporal annotations we
currently only evaluate on. Choose the selection metric before the model, since validation
precision at a realistic base rate would have picked a materially better product. Attack
the shortcut directly by stratifying evaluation across day and night. And run a three-month
pilot scoped to the incidents we actually detect.

---

## 9. Contribution table

*Built from `git log --all` and the ownership list in `CLAUDE.md`. Author names merged
across GitHub identities. Each member confirms their own row before submission.*

| Member | What they built | Main files |
|---|---|---|
| **Santiago Landínez** *(coordinator)* | Planned the project and split the work; set up the repository, package structure, conda environment, `CLAUDE.md`, CI and README. Downloaded and verified the 103 GB UCF-Crime archive on the IE cluster; built the data pipeline (frame extraction at 2 fps, ResNet-18 feature cache, public I3D features) as SLURM jobs; ran the cluster training jobs for the team (baseline, frame CNNs, 14-class, MIL). Built the Streamlit prototype — ranking, timeline, face pixelation — and the demo clips. Ran the final reproducibility check and wrote the data-pipeline and prototype sections | `frames.py`, `features.py`, `app/`, `scripts/` |
| **Carla Palmes** | Face blurring, shared plot style, the full EDA and the shortcut check, the Data section, error analysis across all models | `privacy.py`, `eda.py`, notebooks 01 & 06 |
| **Massimo Vitale** | PyTorch datasets, the frame-level CNN with two-stage fine-tuning and aggregation, two ablations, the 14-class task | `datasets.py`, `train_cnn.py` |
| **Federico Mendez** | The evaluation module every result passes through, stratified splits with leakage checks, the frozen-feature baseline, weak-label MIL | `metrics.py`, `splits.py`, `models/mil.py` |
| **Sofia Paparo** | Temporal models — CNN-LSTM and a Transformer encoder with an eight-configuration validation search — plus R(2+1)D-18 | `models/temporal.py` |
| **Hamza Almadi** | Report structure and assembly, business case and unit economics, Responsible AI, results summary, slides and timings, team Q&A prep, AI-use declaration | `docs/`, `results/summary.md` |

*Commit counts are deliberately omitted: two commits delivered the entire evaluation module
every number here passes through, while many others are small edits. The table records what
was built. Work done outside git — cluster runs, debugging, review — is included above.*

---

## 10. Declaration of AI-assistant use

We used AI assistants throughout, primarily Claude Code for implementation. A shared
`CLAUDE.md` in the repository set common rules for every member's sessions: file ownership,
the no-leakage data rules, the results format, and an explicit instruction never to invent
results, numbers or citations.

Every member wrote or directed the code for their own files, read the diff before
committing, and can explain it. All numerical results come from code we ran ourselves; no
figure here was produced by an assistant without being computed from `results/`. External
sources were opened and checked before citation, and claims we could not verify are marked
as assumptions or omitted — including a widely cited industry statistic on operator
attention, dropped after we failed to trace it to its source.

| Member | Used an assistant for | Verified how |
|---|---|---|
| Santiago Landínez | Claude to plan the project and split the work, review teammates' code and plans, debug cluster (SLURM) and git commands, and edit the wording of his report sections; Claude Code to write and test parts of the pipeline, the app, and the reproducibility and timing checks | All code read, tested (283 automated tests) and run by him; every reported number comes from our own runs |
| Carla Palmes | | |
| Massimo Vitale | Claude Code in VS Code, to help write and test `datasets.py`, `models/cnn.py`, `train_cnn.py` and `notebooks/03_cnn_frames.ipynb` | Reviewed every change, ran the tests, and checked every number against the files in `results/`. Final training runs were done on the IE cluster |
| Federico Mendez | | |
| Sofia Paparo | | |
| Hamza Almadi | | |

*Each member completes their own row: two or three lines on what they used an assistant
for, and how they checked the output.*

---

## References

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
