# CrimeWatch — Results summary

Owner: Hamza Almadi · Skeleton created 3 Nov 2026 · **Placeholders until the results
freeze on Thu 19 Nov 2026**

> Nothing in this file is filled in by hand. Every number comes from
> `results/<model_name>/metrics.json` via `crimewatch.metrics.build_comparison_table()`.
> If a cell is empty, that experiment has not been run. Do not write a number here that
> the code did not produce.

---

## Objective

Flag crime events in CCTV footage so a shopping-centre security operator reviews a
short ranked queue of clips instead of hours of recordings.

- **Dataset:** UCF-Crime — 1,900 untrimmed real-world surveillance videos, 128 hours,
  13 crime classes plus Normal
  ([Sultani, Chen & Shah, CVPR 2018](https://www.crcv.ucf.edu/projects/real-world/)).
- **Main task:** binary video classification, crime = 1 vs normal = 0.
- **Extensions:** 14-class classification and weak-label MIL (cut-off Mon 16 Nov).
- **Protocol:** validation = 15 % of official train, stratified by class, split by
  video, seed 42. **The test split is evaluated once per model**, after the threshold
  has been fixed on validation.
- **Primary metric:** video-level ROC-AUC, with recall on the crime class at the chosen
  operating point as the business-facing number. Frame-level AUC against the temporal
  annotations where segment scores exist.

## Results

### Binary: crime vs normal

| Model | Val AUC | Test ROC-AUC [95 % CI] | PR-AUC | F1 | Recall (crime) | Frame-level AUC |
|---|---|---|---|---|---|---|
| `baseline_logreg` | — | — | — | — | — | — |
| `cnn_resnet18_binary` | — | — | — | — | — | — |
| `cnn_lstm` | — | — | — | — | — | — |
| `r2plus1d_18` *(stretch)* | — | — | — | — | — | — |
| `mil_resnet18` *(stretch)* | — | — | — | — | — | — |
| `mil_i3d` *(stretch)* | — | — | — | — | — | — |

Operating point: threshold chosen on validation. Rule used: _TBD — `max_f1` or
`min_recall=0.9`, decided once we see the validation curves._

### 14-class *(stretch)*

| Model | Macro-F1 | Weakest classes | Notes |
|---|---|---|---|
| `baseline_logreg_14class` | — | — | — |
| `cnn_resnet18_14class` | — | — | — |

Per-class test counts are small for several classes — report them alongside any
per-class metric rather than quoting macro-F1 alone.

## Conclusions

_Written after 19 Nov. Three to five bullets, each tied to a number in the table above._

- Best model and by how much it beats the frozen-feature baseline: —
- Whether temporal modelling beat frame-level: —
- Whether weak-label MIL beat supervised video-level training: —
- What the frame-level AUC says about *where* the models fire: —
- The operating point we would ship, and its precision cost: —

## Limitations

_Expand after the error analysis. Starting points, all known in advance:_

- Test set is 290 videos; confidence intervals are wide. Report CIs, not point
  estimates alone.
- Labels are video-level and weak: a crime video is mostly normal footage.
- UCF-Crime is not Spanish shopping-centre footage — camera placement, lighting and
  scene type differ from the deployment target.
- Class imbalance across the 13 crime types; some have very few test videos.
- No deployment, so no evidence on real-world review time or theft reduction.

## Reproduce

```bash
conda env create -f environment.yml
conda activate crimewatch
python -m pip install -e .
pytest -q
# then see README.md for per-model training commands
```
