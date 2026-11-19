# CrimeWatch — Results summary

Owner: Hamza Almadi · Updated 18 Nov 2026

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
  segments.
- **Protocol:** validation = 15 % of official train, stratified by class, split by whole
  video, seed 42. **The test split is evaluated once per model**, after the threshold is
  fixed on validation. 1,368 train / 242 validation / 290 test videos.
- **Primary metric:** video-level ROC-AUC with a bootstrap 95 % CI (1,000 resamples,
  seed 42). Recall on the crime class is the business-facing number. Frame-level AUC is
  measured against the temporal annotations of the test videos.

## Results

### Binary: crime vs normal

| Model | Val AUC | Test ROC-AUC [95 % CI] | PR-AUC | F1 | Recall | Precision | False alarm rate | Frame AUC |
|---|---|---|---|---|---|---|---|---|
| Image properties only *(reference)* | 0.698 ± 0.033 | not run on test | — | — | — | — | — | — |
| **`cnn_efficientnet_b0_binary`** *(selected)* | **0.943** | 0.909 [0.875, 0.940] | 0.902 | 0.836 | 0.857 | 0.816 | 0.180 | 0.781 |
| `cnn_resnet18_binary` | 0.929 | 0.943 [0.917, 0.966] | 0.945 | 0.857 | 0.900 | 0.818 | 0.187 | 0.791 |
| `baseline_logreg` | not run | not run | — | — | — | — | — | — |
| `cnn_lstm` | not run | not run | — | — | — | — | — | — |
| `mil_resnet18` / `mil_i3d` | not run | not run | — | — | — | — | — | — |

The **image-properties reference** is not one of our models: it is a logistic regression
on brightness, contrast, sharpness and colourfulness only, fitted on the training split
with 5-fold cross-validation (Section 3.5 of the Data section). It contains no image
content at all, so it is the floor a real model must clear.

**Model selection.** The selected model is the one with the higher **validation** AUC,
decided before the test split was touched: `cnn_efficientnet_b0_binary` (0.943 vs 0.929).
That is the model the prototype ships and the model every deployment number below refers
to. `cnn_resnet18_binary` has the higher *test* score (0.943 vs 0.909) and is reported as a
comparison only — promoting it would mean selecting a model on the test set, which is the
one thing this protocol exists to prevent. The intervals overlap, so neither result shows a
real difference between the backbones.

**Operating point.** Threshold chosen on validation with the `max_f1` rule (0.516), then
applied once to test. At that point `cnn_efficientnet_b0_binary` gives:

| | Predicted crime | Predicted normal |
|---|---|---|
| **Actually crime** (140) | 120 | 20 |
| **Actually normal** (150) | 27 | 123 |

Recall 0.857, precision 0.816, false-alarm rate 0.180.

### Ablations (validation only, ResNet-18)

| Variant | Val AUC | Difference |
|---|---|---|
| Frozen backbone, head only | 0.917 | −0.012 |
| No augmentation | 0.9291 | −0.0001 |
| Full fine-tune with augmentation | 0.9292 | — |

These were deliberately not evaluated on test: the test split is used once per model, and
ablations are a validation-set question.

### 14-class

Not run. `train_cnn.py --task multiclass` exists on `massimo/multiclass` but produced no
results folder before the freeze.

## Conclusions

1. **The approach works, and it is not just reading the camera.** Our selected model
   reaches test ROC-AUC 0.909 against an image-properties floor of 0.698. That gap is the
   evidence that the network learned something about events rather than about equipment —
   a check worth making, because crime videos in this dataset are systematically
   lower-quality footage (Section 3.5).
2. **At the shipped operating point we catch 120 of 140 crime videos and raise 27 false
   alarms on 150 normal ones** — recall 0.857, false alarm rate 0.180. That trade is
   deliberate: in triage a missed incident costs more than an extra clip in the queue.
3. **The model finds the right video more reliably than the right moment.** Frame-level
   AUC is 0.781 against 0.909 at video level. This matters commercially, because the
   product's value is the timeline telling an operator *which 8 seconds* to watch.
4. **We cannot say which backbone is better, which is exactly why the rule is fixed in
   advance.** EfficientNet-B0 wins on validation (0.943 vs 0.929) and loses on test
   (0.909 vs 0.943), and the confidence intervals overlap. With 290 test videos, model
   selection at this margin is noise — so it is decided on validation, which hands us the
   model with the lower test score. We report it that way on purpose.
5. **Fine-tuning earns its place; augmentation did not measurably help.** Unfreezing the
   last blocks is worth about 1.2 validation AUC points over a frozen backbone. Our
   augmentation set changed validation AUC by 0.0001, which is nothing. We report it
   rather than quietly dropping the ablation.
6. **One architecture family only.** The planned frozen-feature baseline, CNN-LSTM and
   weak-label MIL were not completed, so we have no evidence about whether temporal
   modelling or multiple-instance learning would help on this data. That is a gap in our
   evidence, not a finding about those methods.

## Limitations

- **Small test set.** 290 videos; the 95 % CI on our best model spans [0.917, 0.966],
  about five points wide. Differences smaller than that are not interpretable.
- **Validation and test disagree on model ranking**, which is the same small-sample
  problem seen from the other side.
- **Weak labels.** The median crime video is only **14 %** crime by duration and 51 % of
  events last one 8-second segment or less, so most frame labels in a crime video are
  wrong.
- **Uncertain ground truth.** Independent re-annotation of UCF-Crime found inter-annotator
  agreement of Fleiss' κ = 0.51, so frame-level AUC should be read as indicative.
- **Segment imbalance.** Videos are balanced 50/50 but **73.8 % of training segments come
  from normal videos**, and the longest 1 % of videos supply 31.1 % of all segments.
- **A measurable shortcut.** Image properties alone reach AUC 0.698; a model that fires on
  dark or low-quality footage would concentrate attention on particular cameras and times.
- **Balanced data, unbalanced reality.** The test set is 48 % crime. In a real centre
  crime is a tiny fraction of footage, so most alarms would be false even at this accuracy.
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
