# CrimeWatch: rules for Claude Code

## Project
IE University group project (AI: Machine Learning & Analytics, Prof. Paula Delgado-Santos).
Goal: flag crime events in CCTV video with UCF-Crime (Sultani, Chen & Shah, CVPR 2018).
Main task: binary video classification (crime = 1, normal = 0).
Extensions: 14-class classification (13 crime classes + Normal) and weak-label MIL.
Target user: security operators in shopping centres. Deadline: 24 Nov 2026.
Graded on: business value, originality, data + EDA, methodology (baseline + deep-learning
models from the course, with justified architecture/loss/optimiser/hyperparameters),
evaluation without leakage, working prototype, reproducible Session 6 package structure.

## Ownership (only edit files of the person you are helping)
- Santi: pyproject.toml, environment.yml, CLAUDE.md, README.md, config.py, utils.py,
  frames.py, features.py, share.py, models/base.py, app/, scripts/
- Fede: splits.py, metrics.py, models/baseline.py, models/mil.py, train_mil.py,
  notebooks/02_baseline.ipynb, notebooks/05_mil.ipynb
- Massimo: datasets.py, models/cnn.py, train_cnn.py, notebooks/03_cnn_frames.ipynb
- Sofia: models/temporal.py, train_temporal.py, notebooks/04_temporal.ipynb
- Carla: privacy.py, viz.py, notebooks/01_eda.ipynb, notebooks/06_error_analysis.ipynb, eda.py, errors.py
- Hamza: docs/, results/summary.md
If a change is needed in someone else's file, stop and tell the user to coordinate.

## Environment
- macOS laptops, conda env "crimewatch", Python 3.11, `python -m pip install -e .`
- Always get the device with crimewatch.utils.get_device() (cuda -> mps -> cpu).
  Code must run on all three without edits. Cluster runs use scripts/*.slurm.
- New dependency: add it to environment.yml AND pyproject.toml, tell the user it is a
  shared-file change that needs its own PR.

## Data rules (no leakage)
- Official split files: data/annotations/Anomaly_Train.txt, Anomaly_Test.txt.
- The test split is used ONLY for final evaluation: never for training, tuning, early
  stopping, threshold selection or model choice.
- Validation = 15% of official train videos, stratified by class, split by video, seed 42.
- Splits: data/splits/{train,val,test}.csv with columns
  video_id, rel_path, class_name, label, split.
- Frames or segments of one video never appear in two splits.
- Preprocessing: 2 fps, 224x224, ImageNet normalisation, segments of 16 frames (8 s).
  Short videos are padded by repeating the last frame.
- Never commit raw videos, frames or features. All paths come from crimewatch.config.

## Code conventions
- Reusable code lives in src/crimewatch/. Notebooks import from the package, run, explain.
- Type hints, Google-style docstrings, small functions, set_seed(42) everywhere.
- Every model saves through crimewatch.metrics.save_results(model_name, ...) into
  results/<model_name>/:
  metrics.json, config.json (hyperparameters),
  predictions.csv (video_id, split, label, class_name, score, pred),
  segment_scores.csv when available (video_id, segment_idx, start_sec, end_sec, score).
- Video score from segment scores = max over segments unless the method defines otherwise.
- Decision thresholds are chosen on validation only.
- Figures go to results/figures/ through crimewatch.viz: title, axis labels,
  meaningful file name, dpi 150.
- Every module has tests in tests/ that run in seconds on CPU with tiny fake data.
  Run `pytest -q` before saying a task is done.
- Cite external code and pretrained weights in a comment and in README "References".
- Laptop-friendly by default: scripts accept --max-videos / --subset for quick runs.

## Responsible AI
- No face recognition or identification of people, ever.
- Any frame shown in a notebook, figure, the app or slides goes through
  crimewatch.privacy.blur_faces first. Prefer plots of scores over showing footage.

## How to work with the user
- Propose a short plan first and wait for approval before writing a lot of code.
- Prefer simple code the student can explain in an oral Q&A. After each task, explain
  in plain language what you built and why (architecture, loss, optimiser, hyperparameters).
- Work on the user's feature branch in small commits. Never commit to main.
  Do not push or open PRs unless asked.
- Never invent results, numbers or citations. If something has not been run, say so.
