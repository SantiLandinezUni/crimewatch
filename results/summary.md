# CrimeWatch — Results summary

Owner: Hamza Almadi · Updated 21 Nov 2026

> Every number here was read from `results/<model_name>/metrics.json`, the same files
> `crimewatch.metrics.build_comparison_table()` reads. Nothing is estimated or rounded by
> hand beyond the displayed decimals. Where a model was not run, the row says so rather
> than being filled in.

---

## Objective

Flag crime events in CCTV footage so a shopping-centre security operator reviews a short
ranked queue of clips instead of hours of recordings.

- **Dataset:** UCF-Crime — 1,900 untrimmed real-world surveillance videos, 127.5 hours,
  13 crime classes plus Normal ([Sultani, Chen & Shah, CVPR 2018](https://www.crcv.ucf.edu/projects/real-world/)).
- **Task:** binary video classification, crime = 1 vs normal = 0, scored over 8-second
  segments. A 14-class variant is reported separately.
- **Protocol:** validation = 15 % of official train, stratified by class, split by whole
  video, seed 42. **The test split is evaluated once per model**, after the threshold is
  fixed on validation. 1,368 train / 242 validation / 290 test videos.
- **Primary metric:** video-level ROC-AUC with a bootstrap 95 % CI (1,000 resamples,
  seed 42). Recall on the crime class is the business-facing number. Frame-level AUC is
  measured against the temporal annotations of the test videos.
- **Selection rule:** the model we call ours is the one with the highest **validation**
  AUC, fixed before test. That rule selects `cnn_efficientnet_b0_binary`, which is not the
  model with the best test score. See Conclusion 2.

## Results

### Binary: crime vs normal

| Model | Val AUC | Test ROC-AUC [95 % CI] | PR-AUC | F1 | Recall | Precision | False alarm rate | Frame AUC |
|---|---|---|---|---|---|---|---|---|
| Image properties only *(reference)* | 0.698 ± 0.033 | not run on test | — | — | — | — | — | — |
| **`cnn_efficientnet_b0_binary`** *(selected)* | **0.943** | 0.909 [0.875, 0.940] | 0.902 | 0.836 | 0.857 | 0.816 | 0.180 | 0.781 |
| `cnn_resnet18_binary` | 0.929 | 0.943 [0.917, 0.966] | 0.945 | 0.857 | 0.900 | 0.818 | 0.187 | 0.791 |
| `baseline_logreg` | 0.922 | 0.921 [0.889, 0.950] | 0.926 | 0.853 | 0.893 | 0.817 | 0.187 | 0.784 |
| `cnn_lstm` *(Transformer encoder)* | 0.912 | 0.925 [0.891, 0.955] | 0.898 | 0.856 | 0.807 | **0.911** | **0.073** | 0.780 |
| `mil_i3d` *(weak-label MIL, I3D features)* | 0.931 | 0.928 [0.896, 0.956] | 0.924 | 0.863 | 0.879 | 0.848 | 0.147 | **0.807** |
| `mil_resnet18` | not run | not run | — | — | — | — | — | — |

The **image-properties reference** is not one of our models: it is a logistic regression
on brightness, contrast, sharpness and colourfulness only, fitted on the training split
with 5-fold cross-validation (Section 3.5 of the Data section). It contains no image
content at all, so it is the floor a real model must clear.

`baseline_logreg` is a different thing again: a logistic regression on **frozen**
ResNet-18 ImageNet features (512-d, averaged over each 16-frame segment), C tuned on
validation. It never updates a single convolutional weight.

> **Naming.** The directory `cnn_lstm` holds a **Transformer encoder**, not an LSTM. Both
> were searched on validation (`results/cnn_lstm/search.csv`, 8 configurations); the
> Transformer at hidden 128, k = 3 won with validation AUC 0.9119 against the best LSTM's
> 0.9108. The folder name is historical and should be renamed before submission, or the
> report and the repository will disagree.

**Operating point.** Threshold chosen on validation with the `max_f1` rule (0.516), then
applied once to test. At that point `cnn_efficientnet_b0_binary` gives:

| | Predicted crime | Predicted normal |
|---|---|---|
| **Actually crime** (140) | 120 | 20 |
| **Actually normal** (150) | 27 | 123 |

Recall 0.857, precision 0.816, false-alarm rate 0.180.

For comparison, `cnn_lstm` at its own validation-chosen threshold (0.676) gives 113 / 27
and 11 / 139 — twenty fewer true positives, but **seventeen fewer false alarms**.

### What happens at a realistic crime rate

Our test set is 48 % crime. A shopping centre is not. Holding each model's measured
operating point fixed and varying only how often crime actually appears:

| Model | Recall | False alarm rate | Precision @ 1 % | Clips per real incident |
|---|---:|---:|---:|---:|
| `cnn_resnet18_binary` | 0.900 | 0.187 | 4.6 % | 21.5 |
| `cnn_efficientnet_b0_binary` *(selected)* | 0.857 | 0.180 | 4.6 % | 21.8 |
| `baseline_logreg` | 0.893 | 0.187 | 4.6 % | 21.7 |
| `cnn_efficientnet_b0_multiclass` | 0.743 | 0.127 | 5.6 % | 17.9 |
| `mil_i3d` | 0.879 | 0.147 | 5.7 % | 17.5 |
| **`cnn_lstm`** | 0.807 | 0.073 | **10.0 %** | **10.0** |

This table reorders the models completely. On AUC they are indistinguishable; on the
number that decides whether an operator trusts the queue, `cnn_lstm` is more than twice as
good as everything else.

### Ablations (validation only, ResNet-18)

| Variant | Val AUC | Difference |
|---|---|---|
| Frozen backbone, head only | 0.917 | −0.012 |
| No augmentation | 0.9291 | −0.0001 |
| Full fine-tune with augmentation | 0.9292 | — |

These were deliberately not evaluated on test: the test split is used once per model, and
ablations are a validation-set question.

### 14-class

`cnn_efficientnet_b0_multiclass`, trained with class weights (chosen on validation against
a weighted sampler): **test macro-F1 0.209**, binary-collapsed ROC-AUC 0.897
[0.858, 0.931], per-class accuracy 0.476. Validation macro-F1 was 0.367, so the model
loses roughly 0.16 macro-F1 between validation and test — the clearest overfitting signal
anywhere in our results.

Per-class test F1, best to worst: RoadAccidents 0.47, Stealing 0.38, Arson 0.25,
Explosion 0.24, Assault 0.20, Arrest 0.18, Fighting 0.17, Burglary 0.13, Shooting 0.08,
Robbery 0.05, and **Abuse, Shoplifting and Vandalism at 0.00**.

**Shoplifting in the 14-class model: recall 0.000 on 21 test videos**, precision and F1
also zero. Read this against the binary model, which flags **76.2 %** of those same videos
as crime: we detect shoplifting adequately and cannot *name* it. The 14-class failure has
29 training videos, the shortest events in the dataset and the noisiest labels behind it
(Section 3.4).

## Conclusions

1. **The approach works, and it is not just reading the camera.** Every model clears the
   0.698 image-properties floor by a wide margin. That gap is the evidence the networks
   learned something about events rather than about equipment — a check worth making,
   because crime videos in this dataset are systematically lower-quality footage
   (Section 3.5).
2. **The selection rule cost us the best test number, and we kept it anyway.**
   EfficientNet-B0 has the highest validation AUC (0.943) and is therefore the model we
   selected, shipped and report. Its test AUC is 0.909. ResNet-18 scores 0.943 on test —
   higher — and we decline to headline it, because choosing a model by its test score is
   leakage by hindsight. A 0.909 chosen honestly is worth more than a 0.943 chosen
   afterwards.
3. **Architecture is not the bottleneck; the data is.** A logistic regression on frozen
   ImageNet features reaches test 0.921 and validation 0.922 — inside the confidence
   interval of every fine-tuned CNN we trained, and above our selected model's test score.
   Six methods spanning linear probing, two fine-tuned CNNs, a temporal Transformer, a
   14-class head and weak-label MIL land between 0.897 and 0.943 with overlapping
   intervals. On this dataset, at this resolution, with these labels, the choice of
   architecture does not move the result. This is the most useful thing we learned and it
   is a negative result.
4. **The model you select is not the model you would deploy.** At a realistic 1 % crime
   rate, `cnn_lstm` reaches 10.0 % precision against 4.6 % for the three high-recall
   models — one real incident per 10 clips reviewed instead of one per 22. AUC cannot see
   this, because AUC is threshold-free and the difference lives entirely in the false-alarm
   rate. If we were choosing for a pilot rather than for a report, the selection metric
   should have been validation precision at an assumed base rate, and we would have chosen
   differently. We are stating the rule we actually used and what it cost.
5. **The models find the right video more reliably than the right moment — except one.**
   Frame-level AUC sits at 0.775–0.791 for five of six models against 0.90–0.94 at video
   level, and barely moves between architectures, including the temporal model we expected
   to improve it. `mil_i3d` reaches **0.807**. This matters commercially more than the
   headline AUC, because the product's value is the timeline telling an operator *which 8
   seconds* to watch — so the model we selected on validation AUC is not the model that
   best serves the feature we sell.
6. **Fine-tuning earns little; augmentation earns nothing.** Unfreezing the last blocks is
   worth about 1.2 validation AUC points over a frozen backbone within the CNN, and the
   frozen-feature baseline above suggests even that is marginal. Our augmentation set
   changed validation AUC by 0.0001. We report both rather than dropping the ablations.
7. **The 14-class task does not work.** Macro-F1 0.209 with Shoplifting, Abuse and
   Vandalism at zero, against 0.367 on validation — our clearest overfitting signal. This
   is a limit on naming crimes, not on detecting them: the binary model still flags 60-100 %
   of every crime class. Any product claim about identifying *what kind* of crime is
   occurring is unsupported; the triage claim is unaffected.
8. **Supervision moved the result; architecture did not.** MIL is the only model whose loss
   never assumes a frame label — it ranks segments inside a bag — and it is the only model
   that improved localisation, by 2.5 points of frame AUC over the next best. Read beside
   Conclusion 3, the two findings point the same way: six architectures tied on video-level
   AUC, and the one change that was not architectural is the one that moved. One model and
   a 2.5-point gap on 290 test videos is a direction, not a demonstration, but it is where
   our evidence points and it sets the next step. `mil_resnet18` was not run, so we cannot
   separate MIL's contribution from the I3D features it used — that comparison is the
   obvious follow-up.

## Limitations

- **Small test set.** 290 videos; confidence intervals are four to six points wide.
  Differences smaller than that are not interpretable, and almost all of ours are.
- **Validation and test disagree on model ranking.** EfficientNet-B0 is first on
  validation and fourth on test. This is the same small-sample problem seen from the other
  side, and it is why the selection rule has to be fixed in advance.
- **Weak labels.** The median crime video is only **14 %** crime by duration and 51 % of
  events last one 8-second segment or less, so most frame labels in a crime video are
  wrong.
- **Uncertain ground truth.** Independent re-annotation of UCF-Crime found inter-annotator
  agreement of Fleiss' κ = 0.51, so frame-level AUC should be read as indicative.
- **Segment imbalance.** Videos are balanced 50/50 but **73.8 % of training segments come
  from normal videos**, and the longest 1 % of videos supply 31.1 % of all segments.
- **A measurable shortcut.** Image properties alone reach AUC 0.698; a model that fires on
  dark or low-quality footage would concentrate attention on particular cameras and times.
- **Balanced data, unbalanced reality.** The test set is 48 % crime. At 1 % prevalence even
  our best-precision model leaves nine of ten reviewed clips empty.
- **MIL's gain is confounded.** `mil_i3d` changed the supervision *and* the features
  (Kinetics-trained I3D rather than ImageNet ResNet-18). `mil_resnet18` was not run, so we
  cannot attribute its 0.807 frame AUC to weak-label learning alone.
- **The best-localising model cannot run in our prototype.** The app computes ResNet-18
  features; `mil_i3d` needs I3D features the app cannot produce.
- **No deployment evidence.** No pilot, no control group, no measurement of review time.

## Reproduce

```bash
conda env create -f environment.yml
conda activate crimewatch
python -m pip install -e ".[dev]"
pytest -q
python -m crimewatch.metrics      # rebuilds results/comparison_table.csv from every metrics.json
```

Per-model training commands are in `README.md`.
