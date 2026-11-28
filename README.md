# CrimeWatch: flagging crime events in CCTV video

IE University, AI: Machine Learning & Analytics (Prof. Paula Delgado-Santos). Group project.

**Team.** Santiago Landinez, Federico Mendez, Massimo Vitale, Sofia Paparo, Carla Palmes, Hamza Almadi

**Objective.** Help security operators in shopping centres find the few minutes that matter in
hours of CCTV footage. Using the UCF-Crime dataset (Sultani, Chen & Shah, CVPR 2018), we score each
video for the probability that it contains a crime.

- **Main task:** binary video classification (crime = 1, normal = 0).
- **Extensions:** 14-class classification (13 crime classes + Normal) and weak-label
  multiple-instance learning (MIL), which also says *when* in the video the crime happens.

We compare a baseline with deep-learning models from the course, evaluate them on the official test
split without leakage, and show the model chosen on validation in a Streamlit prototype.

## Project structure

```
crimewatch/
├── README.md              this file
├── CLAUDE.md              team coding rules (in the GitHub repo, not in the submission ZIP)
├── pyproject.toml         package info and dependencies (setuptools, src layout)
├── environment.yml        conda environment "crimewatch" (conda-forge, PyTorch 2.13 pinned)
├── data/                  see data/README.md (videos, frames and features are not committed)
├── notebooks/             01_eda ... 06_error_analysis: import the package, run, explain
├── src/crimewatch/
│   ├── config.py          paths, seed, constants
│   ├── utils.py           get_device (cuda/mps/cpu), set_seed, shard_items
│   ├── frames.py          video -> frames + metadata.csv
│   ├── features.py        ResNet-18 feature cache
│   ├── share.py           dev subset + sample frames for the team
│   ├── splits.py          train/val/test split CSVs
│   ├── metrics.py         shared evaluation + save_results
│   ├── datasets.py        PyTorch datasets
│   ├── privacy.py         face blurring
│   ├── viz.py             shared plot style
│   ├── eda.py             EDA helpers (counts, video table, crime coverage, image quality)
│   ├── errors.py          error analysis helpers (outcomes, recall per class, false alarms by group)
│   ├── models/            base.py (common interface), baseline, cnn, temporal, mil
│   ├── train_*.py         training scripts
│   └── app/               Streamlit prototype (streamlit_app.py page, pipeline.py logic, dummy.py demo model)
├── scripts/               SLURM job files for the cluster (see "Running on the IE cluster")
├── logs/                  SLURM job logs (gitignored)
├── docs/                  report and slide drafts (in the GitHub repo, not in the submission ZIP)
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

**Cluster.** See [Running on the IE cluster](#running-on-the-ie-cluster) below.

## Running on the IE cluster

The heavy steps (frames, features, training) run on IE's SLURM cluster.

- **Login node**: the machine you reach with `ssh rust`. Use it for setup, downloads and submitting
  jobs, never for heavy computing.
- **Compute nodes** (`fortran`, `haskell`, `julia`, shared with everyone) run the jobs you submit with
  `sbatch`. Partitions: `cpu` (default, max 7 days), `gpu` (max 3 days; GPUs `rtx6000ada` and Blackwell
  `rtx6000bb`) and `interactive` (max 8 h). The nodes are often busy, so our jobs ask for modest
  resources and time: small jobs start sooner.
- **Disk**: your home `/home/<user>` is a shared 30 TB NFS disk that every node sees. The data lives in
  `/home/slandinez/crimewatch_data` (`CRIMEWATCH_DATA_DIR`), the repo in `~/crimewatch`.
- **Job files** are in `scripts/`. They all load `scripts/cluster_env.sh` (conda env, data folder,
  private file permissions) and write their logs to `logs/`. **Always submit from the project root**
  (`cd ~/crimewatch`).

Steps 1–6 are needed once per person; steps 7–9 are the data pipeline (Santi only).

### 1. SSH keys, so you don't type passwords (on your Mac)

`ssh rust` jumps through `ssh.iesci.tech` (the `ProxyJump` line in `~/.ssh/config`), so the key must be
on both machines.

```bash
ssh-keygen -t ed25519                                  # makes ~/.ssh/id_ed25519 (private, never share) and id_ed25519.pub (public); choose a passphrase
ssh-copy-id -i ~/.ssh/id_ed25519.pub <user>@ssh.iesci.tech   # copies the public key to the jump host (last time you type the password)
ssh-copy-id -i ~/.ssh/id_ed25519.pub rust              # and to rust ("already exist" is fine: same home)
ssh rust                                               # should log in without a password
```

To type the key's passphrase only once, add this at the top of `~/.ssh/config` on the Mac:

```
Host *
    AddKeysToAgent yes                # keep the unlocked key in memory after first use
    UseKeychain yes                   # store the passphrase in the macOS Keychain
    IdentityFile ~/.ssh/id_ed25519
```

### 2. Clone our private GitHub repo (on the cluster)

We use a **read-only deploy key**: an SSH key that GitHub accepts for this one repository only, and
only for reading. It is the safest simple option on a shared machine:

- if someone ever got the key, they could read this repo and nothing else: no other repos and no
  pushing. It can be revoked in one click;
- your personal GitHub key (which can write to all your repos) never goes on the cluster;
- no SSH agent forwarding (`ssh -A`): while you are logged in, anyone with root on the node could use
  your forwarded key;
- no personal access token, which git would store in a plain-text file.

Code is edited on the Mac and pushed; the cluster only `git pull`s. Results come back with `rsync` (step 9).

```bash
ssh-keygen -t ed25519 -f ~/.ssh/crimewatch_deploy -N "" -C "iecluster-crimewatch-readonly"   # -N "": no passphrase, so pulls never ask
cat ~/.ssh/crimewatch_deploy.pub                       # copy this line
```

On GitHub: repo → **Settings → Deploy keys → Add deploy key**, paste the line, leave **Allow write
access unticked**. Only the repo admin (Santi) can add it, so teammates send Santi their `.pub` line
(public keys are safe to share). Then tell SSH to use this key for GitHub, on GitHub's port 443 (works
even if port 22 is blocked):

```bash
cat >> ~/.ssh/config <<'CFG'
Host github.com
    HostName ssh.github.com
    Port 443
    User git
    IdentityFile ~/.ssh/crimewatch_deploy
    IdentitiesOnly yes
CFG
chmod 600 ~/.ssh/config                                # SSH refuses config files others can write
ssh -T git@github.com                                  # first time: check the fingerprint against docs.github.com "GitHub's SSH key fingerprints"; then "Hi SantiLandinezUni/crimewatch! ..."
git clone git@github.com:SantiLandinezUni/crimewatch.git ~/crimewatch
```

### 3. Install Miniforge (conda) in `~/miniforge3`

The cluster has no conda, only EESSI's Python under `/cvmfs`. Miniforge is a small conda installer
that uses conda-forge, the same channel as `environment.yml`.

```bash
cd ~
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname -s)-$(uname -m).sh"
bash Miniforge3-$(uname -s)-$(uname -m).sh -b -p ~/miniforge3   # -b: no questions, -p: install folder
rm Miniforge3-*.sh
source ~/miniforge3/bin/activate                      # conda for this shell only
conda --version
```

We skip `conda init`: it edits `~/.bashrc` so conda starts in every shell, mixed with EESSI's setup.
Activate it when you need it instead (the jobs do it in `scripts/cluster_env.sh`). Optional shortcut:
`echo 'alias cw="source ~/miniforge3/bin/activate crimewatch && cd ~/crimewatch"' >> ~/.bashrc`.

### 4. Create the `crimewatch` environment with CUDA PyTorch

The login node has no GPU, so conda would think CUDA is unavailable and install the CPU-only PyTorch.
`CONDA_OVERRIDE_CUDA=12.8` tells conda to act as if the machine had a CUDA 12.8 driver, so it installs
the CUDA build, which then uses the GPU on the GPU nodes. 12.8 matches the cluster's CUDA module and is
the first CUDA version that supports the Blackwell GPUs.

```bash
cd ~/crimewatch
CONDA_OVERRIDE_CUDA=12.8 conda env create -f environment.yml    # can take a while
source ~/miniforge3/bin/activate crimewatch
python -m pip install -e .
python -c "import torch; print(torch.__version__, '| CUDA build:', torch.version.cuda)"   # must show a CUDA version, not None
pytest -q                                              # tests run on the CPU; the GPU is checked in step 6
```

If it prints `None`, force the CUDA build: `CONDA_OVERRIDE_CUDA=12.8 conda install "pytorch=2.13=cuda*"`.

### 5. Download the ResNet-18 weights on the login node

Compute nodes may have no internet (step 6 tells us), so download the pretrained weights now. They go to
`~/.cache/torch`, on the shared disk, where the jobs find them.

```bash
python -m crimewatch.features --download-weights
```

### 6. Check a GPU node

```bash
sbatch scripts/check_gpu.slurm                         # any GPU type
sbatch --gres=gpu:rtx6000bb:1 scripts/check_gpu.slurm  # a Blackwell GPU
squeue -u $USER                                        # PD = waiting, R = running, gone = finished
cat logs/check_gpu_<job id>.out
```

You want `torch.cuda.is_available(): True`, the GPU name and a matmul time. The `internet:` lines say
whether compute nodes can download things. If the Blackwell test fails (e.g. "no kernel image is
available"), use `--gres=gpu:rtx6000ada:1` in the GPU jobs. If `nvidia-smi` shows a CUDA version below
12.8, recreate the env with `CONDA_OVERRIDE_CUDA` set to that version.

Useful SLURM commands: `squeue -u $USER` (my jobs), `scancel <job id>` (cancel),
`sacct -j <job id> --format=JobID,State,Elapsed,MaxRSS` (how long it took and its peak memory, to
adjust `--time` and `--mem`), `sinfo -p gpu` (how busy the GPU nodes are).

### 7. Check the download (Santi)

The zip downloads on the login node with `nohup wget --no-check-certificate` to
`~/crimewatch_data/zips/UCF_Crimes.zip`. `--no-check-certificate` is needed because UCF's server sends a
broken certificate chain, so wget cannot confirm the server's identity. We check the file ourselves
instead: exact size, and the CRC checksum that the zip stores for every file inside it.

```bash
pgrep -a wget                                          # no output = the download has finished
sbatch scripts/verify_download.sh
cat logs/verify_zip_<job id>.out
```

Expected: the size is OK, unzip reports no errors, then the list of folders with videos. Every official
video must be found (1900 = 1610 train + 290 test, missing 0, no duplicates), and `z_Normal_Videos_event`
appears under "Videos we skip". The zip's own `Anomaly_Train.txt` is corrupted and never used: ours in
`data/annotations/` is the reference. If videos are missing, stop: the zip's folder names differ from
the split files and `crimewatch.frames.rel_path_of` must be adapted first.

### 8. Frames → metadata → features (Santi)

`extract_frames.slurm` runs 8 tasks. Each reads its videos straight from the zip, one at a time per
core, and deletes each copy once its frames are saved, so the zip is never fully unzipped. Disk while it
runs: the zip (103 GB, kept until we are sure everything worked) + the frames (17 GB) + a few videos at a time.

```bash
cd ~/crimewatch
JID=$(sbatch --parsable scripts/extract_frames.slurm)          # --parsable: print only the job id
sbatch --dependency=afterok:$JID scripts/merge_metadata.slurm  # starts by itself when all 8 tasks succeed
tail -f logs/frames_${JID}_0.out                               # follow task 0 (Ctrl+C stops watching, not the job)
du -sh ~/crimewatch_data/*                                     # disk use
```

- The merge log must say **1900 videos**.
- If a task failed: `grep FAILED logs/frames_${JID}_*.out`, re-run only that task
  (`sbatch --array=3 scripts/extract_frames.slurm`; finished videos are skipped), then
  `sbatch scripts/merge_metadata.slurm`.
- Then the features: `sbatch scripts/extract_features.slurm` (4 tasks, at most 2 GPUs at once).
- `ls ~/crimewatch_data/raw` should end up empty: a video left there failed.
- Only when frames, metadata and features are checked: `rm ~/crimewatch_data/zips/UCF_Crimes.zip`.

### 9. Package for the team Drive and copy it to your Mac (Santi)

On the cluster, in an interactive session (a shell on a compute node, so the login node stays free):

```bash
srun --partition=interactive --cpus-per-task=2 --mem=4G --time=01:00:00 --pty bash
source ~/miniforge3/bin/activate crimewatch && cd ~/crimewatch
export CRIMEWATCH_DATA_DIR=/home/slandinez/crimewatch_data
bash scripts/package_for_team.sh                       # writes ~/crimewatch_data/package/
exit                                                   # leave the compute node
```

On the Mac:

```bash
rsync -avP rust:/home/slandinez/crimewatch_data/package/ ~/Downloads/crimewatch_package/
```

`rust:` uses the alias in `~/.ssh/config`, so rsync goes through the jump host by itself. `-a` keeps
folders and timestamps, `-v` lists the files, `-P` shows progress and resumes a broken transfer (just
run it again). The `/` at the end of the source copies what is *inside* `package/`. Upload the three
files to the **team-only** Drive folder (see the privacy note in `scripts/package_for_team.sh`).

### 10. Training jobs for teammates

`scripts/train_cnn.slurm` (Massimo), `train_temporal.slurm` (Sofia) and `train_mil.slurm` (Fede) ask
for 1 GPU with sensible time and memory. Do steps 2–6 in your own account, then submit from the project
root with the options from the training table ("How to reproduce") after the script name, e.g.
`sbatch scripts/train_cnn.slurm --task binary --arch efficientnet_b0` (sbatch passes them to the
script). The data is read from Santi's folder (step 11); results go to `results/` in your clone. After a run, `sacct` (step 6) shows the time
and memory it really used: adjust `--time` and `--mem` to match.

### 11. Sharing the data with teammates (read-only)

Everyone's unix group is `Students`, which is probably **every student on the cluster**. Giving that
group access (`chmod g+r`) would let any student read UCF-Crime footage of real people, which the
licence and our privacy rules do not allow. Instead we give **read access to each teammate by name**
with ACLs (access control lists: extra permission entries for named users), and only to the processed
data (`frames/`, `features/`, `metadata.csv`), never to `zips/` or `raw/`.

```bash
ls -ld ~ ~/crimewatch_data          # drwx------ = only you. Letters after the first four = others already have access
M=<teammate's cluster username>
setfacl -m u:$M:x ~ ~/crimewatch_data                                       # x on a folder: may pass through it, not list it
setfacl -R -m u:$M:rX,d:u:$M:rX ~/crimewatch_data/frames ~/crimewatch_data/features
setfacl -m u:$M:r ~/crimewatch_data/metadata.csv
getfacl ~/crimewatch_data/features | grep $M                                # expect user:<name>:r-x and default:user:<name>:r-x
```

- `r` = read files, `X` (capital) = enter folders (not execute files), `-R` = everything inside,
  `d:` = **default** ACL: files created later in that folder get the same entry automatically.
- Our jobs use `umask 077`, so new files are private. Inside a folder with a default ACL, Linux applies
  the ACL instead of the umask, so teammates can still read new frames and features. Check:
  `touch ~/crimewatch_data/features/t && getfacl ~/crimewatch_data/features/t && rm ~/crimewatch_data/features/t`
  should list `user:<name>:r--`.
- The teammate tests with `ls /home/slandinez/crimewatch_data/features/resnet18 | head` (works) and
  `ls /home/slandinez` (Permission denied: your home stays closed).
- Remove access: `setfacl -R -x u:$M ~/crimewatch_data/frames ~/crimewatch_data/features`.

**If `setfacl` says "Operation not supported"** (some NFS servers have no ACLs), do not fall back to
the `Students` group. Ask IE cluster support for a project group with the six of us (e.g. `crimewatch`), then:

```bash
chgrp crimewatch ~ && chmod 710 ~                      # the group may pass through your home, not list it
chgrp -R crimewatch ~/crimewatch_data && chmod 710 ~/crimewatch_data
chmod -R g+rX ~/crimewatch_data/frames ~/crimewatch_data/features ~/crimewatch_data/metadata.csv
find ~/crimewatch_data/frames ~/crimewatch_data/features -type d -exec chmod g+s {} +   # new files get the group
```

With `umask 077`, new files are not readable by the group, so re-run the `chmod -R g+rX` line after
each pipeline step.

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

**Full pipeline.** Seeds are fixed (`set_seed(42)`); the validation set is 15% of the official training
videos, stratified by class, and the test split is used only for the final evaluation.

1. **Data.** Download UCF-Crime (`data/README.md`), then build the splits:
   `python -m crimewatch.splits` writes `data/splits/{train,val,test}.csv`.
2. **Frames and features** (on the cluster, steps 7–8 of "Running on the IE cluster"):
   - **Frames** (2 fps, 224x224) + `metadata.csv`: `scripts/extract_frames.slurm`, then
     `scripts/merge_metadata.slurm` (`crimewatch.frames`). The frame CNNs train on them, and every
     model's frame-level AUC needs `metadata.csv`.
   - **ResNet-18 features** (frozen ImageNet ResNet-18, 512 numbers per frame) in `features/resnet18/`:
     `python -m crimewatch.features --download-weights` once on the login node, then
     `scripts/extract_features.slurm`. Used by the baseline and the CNN-LSTM.
   - **I3D features** (RTFM's I3D features of UCF-Crime, see References): `scripts/download_i3d.slurm`
     downloads them to `features/i3d/` and writes the crop-averaged copy `features/i3d_mean/`, which is
     what MIL reads.
3. **Train.** One command per model. Every other hyperparameter is the script's default, and the values
   actually used are saved in `results/<model_name>/config.json`.

   | Model | Needs | Command |
   |---|---|---|
   | `baseline_logreg` | ResNet-18 features | `python -m crimewatch.models.baseline` |
   | `cnn_efficientnet_b0_binary` | frames | `python -m crimewatch.train_cnn --task binary --arch efficientnet_b0 --num-workers 8` |
   | `cnn_resnet18_binary` | frames | `python -m crimewatch.train_cnn --task binary --arch resnet18 --num-workers 8` |
   | `cnn_resnet18_binary_frozen` (ablation) | frames | `python -m crimewatch.train_cnn --task binary --arch resnet18 --freeze-only --no-test --num-workers 8` |
   | `cnn_resnet18_binary_noaug` (ablation) | frames | `python -m crimewatch.train_cnn --task binary --arch resnet18 --no-augment --no-test --num-workers 8` |
   | `cnn_efficientnet_b0_multiclass` | frames | `python -m crimewatch.train_cnn --task multiclass --arch efficientnet_b0 --num-workers 8` |
   | `cnn_lstm` | ResNet-18 features | `python -m crimewatch.train_temporal --search` |
   | `mil_i3d` | I3D features (`i3d_mean/`) | `python -m crimewatch.train_mil` |

   - The multiclass run uses the default `--balance compare`: it trains once with class weights and once
     with a balanced sampler, and keeps the one with the better validation macro-F1 (class weights won).
   - `--search` tries encoder (LSTM or Transformer), hidden size (128 or 256) and top-k (1 or 3) on
     validation and keeps the best (`results/cnn_lstm/search.csv`).
   - `--no-test` stops the ablations after validation, so they never touch the test split.
   - Quick laptop check: add `--max-videos 40` to any command (CNN quick runs go to `results/_dev/`).
4. **Comparison table.** `python -m crimewatch.metrics` rebuilds `results/comparison_table.csv` from every
   `results/*/metrics.json` and prints it.
5. **Notebooks.** Run them in order, `01_eda` to `06_error_analysis`, restarting the kernel and running all cells.

**On the IE cluster.** `scripts/train_cnn.slurm`, `train_temporal.slurm` and `train_mil.slurm` ask for one
GPU. Submit from the project root with the options from the table after the script name, e.g.
`sbatch scripts/train_cnn.slurm --task binary --arch efficientnet_b0` (sbatch passes them to the script;
step 10 above). The CNN runs used 8 DataLoader workers: `train_cnn.slurm` adds `--num-workers` itself
(one per CPU core it asks for, 8), so `--num-workers 8` from the table can be left out. The baseline
needs no GPU.

## Run the prototype

An operator dashboard for shopping-centre security teams: upload CCTV clips and see them ranked by how
likely they contain a crime, so the right ones are reviewed first.

```bash
conda activate crimewatch                                     # the app needs the env's ffmpeg and ffprobe
streamlit run src/crimewatch/app/streamlit_app.py --server.address localhost
```

`--server.address localhost` keeps the app on your laptop. Without it, Streamlit also listens on the
network, so others on the same Wi-Fi could open it. A browser tab opens at `http://localhost:8501`.

**What the operator sees** (screenshots in `results/figures/app_*.png`):

- **Ranking table**: one row per uploaded clip (mp4 or avi), the highest crime probability first, a
  "⚠ Review first" flag for clips at or above the threshold, the most suspicious 8-second part and
  the clip length.
- **Per clip**: the score of every 8-second segment over time, with the threshold line and the top
  segment highlighted, plus 3 frames from that segment. Every frame goes through
  `crimewatch.privacy.blur_faces` in strict mode first; UCF frames are small, so they are always
  fully pixelated.
- **Sidebar**: model selector, threshold slider (starts at the threshold chosen on the validation set,
  read from `results/<model>/metrics.json`) and a "How to read this / limitations" box.

**The model: Frame CNN (EfficientNet-B0)**, the default in the selector. It is Massimo's ImageNet-pretrained
EfficientNet-B0, fine-tuned on single frames (`crimewatch.models.cnn`, trained with `crimewatch.train_cnn`).
We picked it over the ResNet-18 version on validation AUC (0.943 vs 0.929); on test it reaches ROC-AUC
0.909 (95% CI 0.875–0.940) and frame-level AUC 0.781. The app uses it exactly as in training:

- frames at 2 fps, 224x224, ImageNet normalisation (`crimewatch.datasets.build_frame_transform(train=False)`);
- arch, dropout and aggregation read from `results/cnn_efficientnet_b0_binary/config.json` (the app checks
  they match the checkpoint);
- segment score = mean of its 16 frame probabilities; **clip score = mean over all frames** (the aggregation
  chosen on validation: mean 0.943, top-3 mean 0.889, max 0.880). So a short incident in a long clip can
  get a low clip score: the sidebar tells operators to check long clips on the timeline;
- default threshold 0.516 (max F1 on validation, `metrics.json`).

**Where the checkpoint comes from.** `results/checkpoints/cnn_efficientnet_b0_binary.pt` (16 MB) was trained
on the IE cluster and is committed to the repo (an exception in `.gitignore`; every other checkpoint stays
out of git), so the app runs from a fresh clone. The model's `config.json` and `metrics.json` come with the
CNN results in `results/cnn_efficientnet_b0_binary/`. If one of them is missing, the app says which file
is missing and how to get it instead of crashing.

**DEMO - not a real model.** The `DummyScorer` (`src/crimewatch/app/dummy.py`) is still in the selector, for
showing the dashboard without a model: random but smooth scores, seeded from the clip's features. The red
banner says so whenever it is selected.

**Privacy.** Each clip is processed in a temporary folder that is deleted right after scoring; only the
scores and the blurred frames stay in memory for the browser session. Clips longer than 10 minutes are
refused before any processing. Streamlit's usage statistics and developer toolbar are turned off in
`.streamlit/config.toml`. No face recognition, no identification of people.

**Speed.** Frame CNN on Santi's MacBook (Apple M1), model already loaded, median of 3 runs on a 2-minute
clip (frame extraction + CNN on every frame + blurring): **3.1 s on MPS, 23.8 s on CPU**. On CPU, upload
short clips during a live demo.

**How it works.** `streamlit_app.py` only lays out the page; the logic is in
`crimewatch.app.pipeline` (tested in `tests/test_app.py`): clip → 2 fps 224x224 frames (`crimewatch.frames`)
→ the model's input (`input_kind`: normalised frames for the frame CNN, ResNet-18 features from
`crimewatch.features` for feature models) → segments of 16 frames (8 s; the last one padded with its last
frame) → `scorer.predict_segments` → clip score (max over segments, unless the model defines its own,
e.g. the frame CNN's mean) → ranking.

**Plugging in another trained model.** Subclass `crimewatch.models.base.VideoScorer` with
`input_kind = "features"` (shape `(n_segments, 16, 512)`) or `"frames"` (shape `(n_segments, 16, 3, 224, 224)`),
save its outputs to `results/<model_name>/` (with a `threshold` key in `metrics.json`) and its checkpoint as
`results/checkpoints/<model_name>.<ext>`, then add a loader `(checkpoint, results folder) -> VideoScorer` to
`MODEL_LOADERS` in `crimewatch/app/pipeline.py`. The model then appears in the selector.

## Results

**Protocol.** Validation is 15% of the official training videos (stratified by class, split by video,
seed 42): 1,368 train, 242 validation and 290 test videos. Hyperparameters, epoch, aggregation and the
decision threshold (max F1 on validation) are all chosen on validation; then each model is evaluated
**once** on the test split, with a bootstrap 95% CI for test ROC-AUC (1,000 resamples).

| Model | Input | Val AUC | Test ROC-AUC [95% CI] | PR-AUC | F1 | Recall | Frame AUC | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| `baseline_logreg` | ResNet-18 features | 0.922 | 0.921 [0.889, 0.950] | 0.926 | 0.853 | 0.893 | 0.784 | — |
| `cnn_efficientnet_b0_binary` **(app)** | frames | 0.943 | 0.909 [0.875, 0.940] | 0.902 | 0.836 | 0.857 | 0.781 | — |
| `cnn_resnet18_binary` | frames | 0.929 | 0.943 [0.917, 0.966] | 0.945 | 0.857 | 0.900 | 0.791 | — |
| `cnn_lstm` (Transformer encoder) | ResNet-18 features | 0.912 | 0.925 [0.891, 0.955] | 0.898 | 0.856 | 0.807 | 0.780 | — |
| `mil_i3d` | I3D features | 0.931 | 0.928 [0.896, 0.956] | 0.924 | 0.863 | 0.879 | 0.807 | — |
| `cnn_efficientnet_b0_multiclass` (14-class) | frames | 0.939 | 0.897 [0.858, 0.931] | 0.893 | 0.791 | 0.743 | 0.775 | 0.209 |

All columns except Val AUC are on the test split. F1 and recall are at the threshold chosen on validation.
Frame AUC compares segment scores with the annotated crime times of the test videos. Source:
`results/comparison_table.csv` (rebuild with `python -m crimewatch.metrics`); details per model in
`results/<model_name>/`.

**What this says.**

- **The app runs the frame CNN EfficientNet-B0.** It has the highest validation AUC of the binary models
  (0.943), and we chose it on validation, before looking at test. On test, ResNet-18 scores higher
  (0.943 vs 0.909), but switching after seeing that would mean using the test split for model choice.
- **At video level all models are statistically tied.** The 95% CIs of all six overlap (the highest lower
  bound, 0.917, is below the lowest upper bound, 0.931), so with 290 test videos we cannot rank them.
- **The simple baseline is as good as the deep models.** A logistic regression on frozen ResNet-18
  features reaches test ROC-AUC 0.921 [0.889, 0.950]; no deep model beats it at video level.
- **MIL localises best.** `mil_i3d` has the highest frame-level AUC (0.807; the others 0.775–0.791): it is
  the best at saying *when* in the video the crime happens, which is what the app's timeline is for.
- **`cnn_lstm` is actually a Transformer.** `cnn_lstm` is the name of the results folder; the grid search on
  validation picked a Transformer encoder, hidden size 128, top-3 segments (`results/cnn_lstm/config.json`).

**Ablations (ResNet-18, validation only).** Run with `--no-test`, so they never touched the test split.

| Variant | Val AUC |
|---|---|
| Full fine-tuning with augmentation (`cnn_resnet18_binary`) | 0.929 |
| Frozen backbone, only the head trained (`cnn_resnet18_binary_frozen`) | 0.917 |
| No augmentation (`cnn_resnet18_binary_noaug`) | 0.929 |

Fine-tuning the backbone helps a little; augmentation makes no difference at 3 decimals.

**14-class extension** (`cnn_efficientnet_b0_multiclass`, 13 crime classes + Normal). Test **macro-F1 is
0.209**: averaged over the 14 classes, the model mostly cannot tell the crime types apart. Accuracy
(0.476) would hide this: Normal is 150 of the 290 test videos, so always answering "Normal" already gives
52% accuracy, more than our model. Seven crime classes have only 2–5 test videos, and Shoplifting, the
most relevant class for a shopping centre, has F1 0.000 on its 21 test videos. As a crime-vs-normal
detector (crime score = 1 − P(Normal)) it is in line with the others (table above).

## Limitations

- **Weak labels.** Labels are per video: a crime video is labelled 1 as a whole, although most of its
  frames show normal activity before and after the event. Frame and segment models therefore train on
  many wrong labels, which is the problem MIL is designed for.
- **Video level vs frame level.** Test ROC-AUC is 0.897–0.943, frame-level AUC only 0.775–0.807. The
  models find the right video more reliably than the right moment, and the moment is what an operator
  needs.
- **Small test set.** 290 videos (140 crime), so the CIs are wide (e.g. EfficientNet-B0 [0.875, 0.940])
  and differences of a few points between models mean nothing.
- **Validation and test disagree on the backbone.** EfficientNet-B0 beats ResNet-18 on validation (0.943 vs
  0.929) and loses on test (0.909 vs 0.943): the same small-sample problem, seen from the other side.
- **Mean aggregation on long clips.** The frame CNNs and the baseline score a video as the mean over the
  whole clip (chosen on validation). A short incident in a long clip gets diluted and can end with a low
  clip score; the app tells operators to check long clips on the timeline. MIL (max over segments) and
  `cnn_lstm` (mean of the top 3 segments) aggregate differently.
- **US footage vs a Spanish mall.** UCF-Crime is mostly US surveillance footage of streets, shops and
  homes, with other cameras, layouts, lighting and behaviour than a Spanish shopping centre. Our numbers
  do not transfer automatically: the model would need to be validated (and probably fine-tuned) on footage
  from the target centre before real use.

## References

- Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos.
  *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition.
  *CVPR*. ImageNet weights: torchvision `ResNet18_Weights.IMAGENET1K_V1`
  (<https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html>), used in
  `crimewatch.features`.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.
  *ICML*. ImageNet weights: torchvision `EfficientNet_B0_Weights.IMAGENET1K_V1`
  (<https://pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html>), the
  starting point of the frame CNN in `crimewatch.models.cnn`, whose fine-tuned checkpoint the app runs.
- FFmpeg (<https://ffmpeg.org>), used in `crimewatch.frames` for frame extraction.
- Streamlit (<https://streamlit.io>), used in `crimewatch.app` for the operator dashboard.
- Viola, P., & Jones, M. (2001). Rapid Object Detection using a Boosted Cascade of Simple Features.
  *CVPR*. OpenCV's bundled Haar cascade (`haarcascade_frontalface_default.xml`), the fallback face
  detector in `crimewatch.privacy` when the YuNet model cannot be loaded.
- Wu, W., Peng, H., & Yu, S. (2023). YuNet: A Tiny Millisecond-level Face Detector. *Machine
  Intelligence Research*, 20(5), 656-665. ONNX model from the OpenCV Model Zoo (MIT licence), bundled in
  `src/crimewatch/assets/` and used by `crimewatch.privacy` to find the faces it blurs.
- Okabe, M., & Ito, K. (2008). Color Universal Design. The colour-blind-safe palette of `crimewatch.viz`.
- van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning
  Research*, 9, 2579-2605. Used in the EDA (`notebooks/01_eda.ipynb`).
- Tian, Y., Pang, G., Chen, Y., Singh, R., Verjans, J. W., & Carneiro, G. (2021). Weakly-supervised Video
  Anomaly Detection with Robust Temporal Feature Magnitude Learning. *ICCV*. Their 10-crop I3D features
  of UCF-Crime, downloaded from a third-party copy
  (<https://huggingface.co/datasets/jinmang2/ucf_crime_tencrop_i3d_seg32>, branch `authors`) because the
  original links are dead; see `data/README.md`, "I3D features". `resample_segments` in
  `crimewatch.features` follows `process_feat` in RTFM's code (<https://github.com/tianyu0207/RTFM>).
- Carreira, J., & Zisserman, A. (2017). Quo Vadis, Action Recognition? A New Model and the Kinetics
  Dataset. *CVPR*. The I3D network behind those features (ResNet-50 version from
  <https://github.com/Tushar-N/pytorch-resnet3d>, according to the RTFM README).
- Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR*. The AdamW optimiser
  used by the frame CNN (`crimewatch.train_cnn`).

## AI-use declaration

We used AI assistants during the project: Claude (Anthropic) for planning, research, reviewing code and
plans, debugging and editing text, and Claude Code to write and test parts of the code under our review.
Every member read, tested and ran the code they own, every number reported comes from our own runs, and
we can explain every part of the code and the report. Each member's use is described in the report,
Section 10 (Declaration of AI-assistant use).
