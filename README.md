# CrimeWatch: flagging crime events in CCTV video

IE University, AI: Machine Learning & Analytics (Prof. Paula Delgado-Santos). Group project, deadline 24 November 2026.

**Team.** Santiago Landinez, Federico Mendez, Massimo Vitale, Sofia Paparo, Carla Palmes, Hamza Almadi

**Objective.** Help security operators in shopping centres find the few minutes that matter in
hours of CCTV footage. Using the UCF-Crime dataset (Sultani, Chen & Shah, CVPR 2018), we score each
video for the probability that it contains a crime.

- **Main task:** binary video classification (crime = 1, normal = 0).
- **Extensions:** 14-class classification (13 crime classes + Normal) and weak-label
  multiple-instance learning (MIL), which also says *when* in the video the crime happens.

We compare a baseline with deep-learning models from the course, evaluate them on the official test
split without leakage, and show the best one in a Streamlit prototype.

## Project structure

```
crimewatch/
├── README.md              this file
├── CLAUDE.md              shared rules for everyone's Claude Code (ownership, data rules, conventions)
├── pyproject.toml         package info and dependencies (setuptools, src layout)
├── environment.yml        conda environment "crimewatch" (conda-forge, PyTorch 2.13 pinned)
├── data/                  see data/README.md (videos, frames and features are not committed)
├── notebooks/             01_eda ... 06_error_analysis: import the package, run, explain
├── src/crimewatch/
│   ├── config.py          paths, seed, constants
│   ├── utils.py           get_device (cuda/mps/cpu), set_seed
│   ├── frames.py          video -> frames + metadata.csv
│   ├── features.py        ResNet-18 feature cache
│   ├── share.py           dev subset + sample frames for the team
│   ├── splits.py          train/val/test split CSVs
│   ├── metrics.py         shared evaluation + save_results
│   ├── datasets.py        PyTorch datasets
│   ├── privacy.py         face blurring
│   ├── viz.py             shared plot style
│   ├── models/            base.py (common interface), baseline, cnn, temporal, mil
│   ├── train_*.py         training scripts
│   └── app/               Streamlit prototype
├── scripts/               SLURM job files for the cluster
├── docs/                  report section drafts
├── results/               figures/, one folder per model, checkpoints/, comparison_table.csv, summary.md
└── tests/                 one test file per module (pytest -q)
```

## Setup

The environment is a **named conda environment** called `crimewatch`. All packages come from
**conda-forge**, because the `pytorch` conda channel is no longer updated. PyTorch is pinned to 2.13
so that every laptop and the cluster run the same version. On an Apple-silicon Mac the GPU is used
through MPS. OpenCV is installed by pip from `pyproject.toml` (not by conda), so there is only one copy of `cv2`.

From the project root (the folder containing `pyproject.toml`):

```bash
conda env create -f environment.yml
conda activate crimewatch
python -m pip install -e .
python -m ipykernel install --user --name crimewatch --display-name "Python (crimewatch)"
```

`-e` installs the package in editable mode, so notebooks and scripts use the code in `src/` directly,
without reinstalling after every change (pytest is already in the conda environment). Check that it works:

```bash
python -c "import crimewatch, torch; from crimewatch.utils import get_device; print('Package works', crimewatch.__version__, '| device:', get_device())"
```

Then in VS Code: open a notebook -> **Select Kernel** -> **Python (crimewatch)**.

If `environment.yml` changes later, update your environment with
`conda env update -f environment.yml --prune`.

**Cluster.** Set `CRIMEWATCH_DATA_DIR` to a scratch folder for the videos, frames and features
(the split files stay in the repo). Job files are in `scripts/`.

## Data

The videos are not included. Download UCF-Crime and place it as described in
[`data/README.md`](data/README.md).

**Source and licence.** UCF-Crime, Center for Research in Computer Vision, University of Central
Florida (<https://www.crcv.ucf.edu/projects/real-world/>). It is released for research use; we use it
only for this course project, never commit or redistribute the videos, and cite Sultani et al. (2018).
The footage shows real people, so no face recognition is done, and every frame shown in the report or
the app is blurred first (`crimewatch.privacy`).

## How to reproduce

**Tests** (do not need the data):

```bash
pytest -q
```

**Full pipeline.** TODO: the pipeline has not been built yet. The planned order is:

1. Download the data (`data/README.md`).
2. Build the splits (`crimewatch.splits`), extract frames (`crimewatch.frames`) and features (`crimewatch.features`).
3. Run the notebooks in order, `01_eda` to `06_error_analysis`, restarting the kernel and running all cells.

Seeds are fixed (`set_seed(42)`); the validation set is 15% of the official training videos,
stratified by class, and the test split is used only for the final evaluation.

## Results

TODO: no model has been trained yet. The final comparison will be in `results/comparison_table.csv`
and `results/summary.md`.

## Limitations

TODO.

## References

- Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos.
  *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition.
  *CVPR*. ImageNet weights: torchvision `ResNet18_Weights.IMAGENET1K_V1`
  (<https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html>), used in
  `crimewatch.features`.
- FFmpeg (<https://ffmpeg.org>), used in `crimewatch.frames` for frame extraction.
- TODO: every other pretrained model and external code used, added when used.

## AI-use declaration

TODO.
