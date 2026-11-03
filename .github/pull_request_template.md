## What changed
<!-- One or two sentences. Which files (only your own, see Ownership in CLAUDE.md)? -->

## How it was tested
<!-- `pytest -q` output, which notebook/script you ran, on which device (cpu / mps / cuda), with --subset? -->

## Results
<!-- New numbers or figures, and where they are saved (results/<model_name>/, results/figures/). Write "none" if not applicable. Never paste numbers that were not actually run. -->

## Rubric criterion
<!-- Which grading criterion this helps: business value, originality, data + EDA, methodology, evaluation without leakage, prototype, reproducibility. -->

## Checklist
- [ ] `pytest -q` passes
- [ ] No videos, frames, features or `.pt` files committed
- [ ] Test split not used for training, tuning, early stopping, thresholds or model choice
- [ ] Any frame shown goes through `crimewatch.privacy.blur_faces`
