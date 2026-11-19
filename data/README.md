# Data: UCF-Crime

The videos are **never committed** to git (about 100 GB, and the dataset is not ours to redistribute).
Each teammate downloads them locally. Only the small split/annotation `.txt` files in `annotations/`
and the split CSVs in `splits/` are committed.

## Where to download

- Project page: <https://www.crcv.ucf.edu/projects/real-world/>
- Dropbox (download in parts): <https://www.dropbox.com/sh/75v5ehq4cdg5g5g/AABvnJSwZI7zXb8_myBA0CLHa?dl=0>
- Direct link to the full archive (103 GB, best from a server such as the IE cluster):

  ```bash
  mkdir -p $CRIMEWATCH_DATA_DIR/zips && cd $CRIMEWATCH_DATA_DIR/zips
  nohup wget -c --no-check-certificate https://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip &   # -c resumes if the download stops
  ```

  `--no-check-certificate` is needed because UCF's server has a broken certificate chain; we check the
  file afterwards with `scripts/verify_download.sh` (exact size, CRC of every file, and the match with our
  split files). On the cluster the zip is not unzipped: `crimewatch.frames --zip` reads the videos straight
  from it (README, "Running on the IE cluster").

## What we need

| Archive / file | Put it in |
|---|---|
| `Anomaly-Videos-Part-1` … `Anomaly-Videos-Part-4` (13 crime classes) | `data/raw/` |
| `Training-Normal-Videos-Part-1`, `Training-Normal-Videos-Part-2` | `data/raw/` |
| `Testing_Normal_Videos` | `data/raw/` |
| Split and temporal-annotation `.txt` files (`Anomaly_Train.txt`, `Anomaly_Test.txt`, temporal annotations) | `data/annotations/` |

> **Warning.** The `Anomaly_Train.txt` inside the zip is corrupted. Use the **standalone**
> `Anomaly_Train.txt` file from the Dropbox folder instead.

`Normal_Videos_for_Event_Recognition` is **not** needed: the team decided that the 14-class extension
reuses our binary train/val/test split (the Normal videos of `Anomaly_Train.txt` / `Anomaly_Test.txt`).

On the cluster, put the videos in `$CRIMEWATCH_DATA_DIR/raw/` instead of `data/raw/`
(see `src/crimewatch/config.py`). The annotation files always stay in the repo's `data/annotations/`.

## Folder layout

```
data/
├── annotations/   official split + temporal annotation .txt files (committed)
├── splits/        train.csv, val.csv, test.csv (committed, built by crimewatch.splits)
├── raw/              videos (gitignored)
├── frames/           <video_id>/000001.jpg ... at 2 fps, 224x224, plus meta.json (gitignored, crimewatch.frames)
├── features/         resnet18/<video_id>.npy, float16, shape (n_frames, 512) (gitignored, crimewatch.features)
│   ├── i3d/          {train,test}/<video_id>_i3d.npy, raw 10-crop I3D, ~10 GB (cluster only, download_i3d.slurm)
│   └── i3d_mean/     the same averaged over the 10 crops, float16, ~0.5 GB (shared, --export-i3d-mean)
├── metadata.csv      one row per video (gitignored, crimewatch.frames --merge)
├── metadata_shards/  one CSV per parallel job, merged into metadata.csv (gitignored)
├── dev_subset/       a few videos per class with the same layout (gitignored, crimewatch.share)
└── package/          zips for the team-only Drive folder (gitignored, scripts/package_for_team.sh)
```

`metadata.csv` columns: `video_id, rel_path, class_name, orig_fps, n_frames, duration_s, width, height,
n_extracted_frames`. `rel_path` is `<class folder>/<file>.mp4`, exactly as in `Anomaly_Train.txt` and
`Anomaly_Test.txt`, so the splits join on it. `n_extracted_frames` can be one less than `2 x duration_s`
when the audio track is longer than the video.

## Processing pipeline

Run from the project root with the `crimewatch` env active. Every path comes from `crimewatch.config`,
so on the cluster `export CRIMEWATCH_DATA_DIR=<scratch folder>` is the only change.

```bash
python -m crimewatch.frames                     # videos in raw/ -> frames/ + metadata_shards/
python -m crimewatch.frames --merge             # metadata_shards/*.csv -> metadata.csv
python -m crimewatch.features --download-weights  # once, needs internet (cluster: on the login node)
python -m crimewatch.features                   # frames/ -> features/resnet18/
python -m crimewatch.share dev-subset --per-class 3
bash scripts/package_for_team.sh
```

- **Quick test:** add `--max-videos 5` (and `--workers 2` for frames).
- **Straight from the zip:** `python -m crimewatch.frames --zip UCF_Crimes.zip --delete-raw` copies each official
  video out of the zip only when its turn comes and deletes it after extraction; `--check-zip UCF_Crimes.zip`
  only checks the zip. On the cluster use `scripts/extract_frames.slurm` (README, "Running on the IE cluster").
- **Cluster (SLURM array jobs):** add `--shard $SLURM_ARRAY_TASK_ID --num-shards <N>`. Each video always goes
  to the same shard (chosen from its name), and each shard writes its own CSV. Add `--delete-raw` to frames to
  free disk space as you go; run `--merge` once after all tasks finish.
- **Resumable:** both steps skip videos that are already done, so a killed job can simply be re-run.
- **Dev subset:** teammates download it and set `CRIMEWATCH_DATA_DIR=<dev_subset folder>`; their code then
  runs unchanged on the small copy.

## I3D features (MIL model)

The MIL model uses pre-extracted I3D features, like most weakly-supervised UCF-Crime papers, instead of
our ResNet-18 features. We do not compute them: `scripts/download_i3d.slurm` downloads them on the cluster.

### Source

RTFM (Tian et al., ICCV 2021) released 10-crop I3D features of UCF-Crime, but on 10 Nov 2026 all four links
in the [RTFM README](https://github.com/tianyu0207/RTFM) (Google Drive and OneDrive) returned 404, and the
[DeepMIL](https://github.com/Roc-Ng/DeepMIL) SharePoint folder asked for a Xidian University login.
We use the only public copy we found:

- <https://huggingface.co/datasets/jinmang2/ucf_crime_tencrop_i3d_seg32>, branch `authors`,
  commit `79a6542a44a09b377bafb7cf596230e0703b0b8d` (pinned in the script, so the files cannot change under us)
- `train.zip`: 4,220,942,192 bytes, SHA-256 `642ff1e868e1291be32a31085a0c9e9b12444b45eebaa622d84396c41f7175f4`
- `test.zip`: 5,704,494,592 bytes, SHA-256 `16be05bbb0f52d24ee929524b92fb5cd4a571a564bf121571dff7dc0e93e6cb2`

**What we could and could not check.** The copy has three branches (`main`, `tushar-n`, `authors`) with
*different* numbers. That `authors` holds RTFM's own features comes only from the branch name and the
commit message ("Upload train features for authors"): the originals are gone, so we cannot compare.
According to the RTFM README, the features come from the I3D ResNet-50 of
[Tushar-N/pytorch-resnet3d](https://github.com/Tushar-N/pytorch-resnet3d) with 10-crop augmentation.
They come from a fixed pretrained network, not from a model trained on our split, so they do not depend
on our train/val/test split.

### Coverage and file names

Files are named `<video_id>_i3d.npy` (`Abuse001_x264_i3d.npy` → `Abuse001_x264`). `train.zip` has exactly
the 1610 videos of `Anomaly_Train.txt` and `test.zip` exactly the 290 of `Anomaly_Test.txt`: all 1900 of our
videos, none missing, none extra (checked from the zips' file lists before downloading; the job checks
again with `--check-i3d`). Our val videos are part of the official train split, so they are in `train/`.

### Shapes

| Folder | Where | Official split | Array in the file | `load_i3d` returns |
|---|---|---|---|---|
| `i3d/train/` | cluster only | train (our train + val) | (10 crops, 32 segments, 2048), float32 | (32, 2048) float32 |
| `i3d/test/` | cluster only | test | (T snippets, 10 crops, 2048), float32 | (T, 2048) float32 |
| `i3d_mean/train/` | cluster + Drive | train (our train + val) | (32, 2048), float16 | (32, 2048) float32 |
| `i3d_mean/test/` | cluster + Drive | test | (T, 2048), float16 | (T, 2048) float32 |

- The 10 crops (4 corners + centre, and their mirror images) are on **axis 0 in train and axis 1 in test**.
  `load_i3d` picks the axis from the folder, then averages the crops.
- **Test row i** = one snippet of 16 consecutive frames at the original frame rate: seconds
  `[16 i / orig_fps, 16 (i + 1) / orig_fps)` (about 0.53 s at 30 fps; `orig_fps` is in `metadata.csv`).
- **Train row j** = the average of the snippets in the j-th of 32 equal parts of the video (the uploader's
  "Segment(32)"), so roughly `[j, j + 1) × duration_s / 32` seconds.
- `load_i3d(video_id, n_segments=32)` averages test videos into 32 parts the same way, so val and test can
  be scored alike and a threshold chosen on val carries over to test.
- These are **not** our 2 fps / 8 s segments (CLAUDE.md): an exception, because the features come pre-extracted.

### Licence and citation

Neither the Hugging Face copy nor the RTFM repo states a licence. The features are derived from UCF-Crime
(research use only), so the same rules apply: team-only Drive folder, no redistribution. Cite:

> Tian, Y., Pang, G., Chen, Y., Singh, R., Verjans, J. W., & Carneiro, G. (2021). Weakly-supervised Video
> Anomaly Detection with Robust Temporal Feature Magnitude Learning. *Proceedings of the IEEE/CVF
> International Conference on Computer Vision (ICCV)*.
>
> Carreira, J., & Zisserman, A. (2017). Quo Vadis, Action Recognition? A New Model and the Kinetics
> Dataset. *CVPR*.

### Usage

```bash
sbatch scripts/download_i3d.slurm                  # cluster: download, unpack, export i3d_mean/, check
python -m crimewatch.features --check-i3d          # 1900/1900? (add "raw" to check i3d/)
```

```python
from crimewatch.features import load_i3d
x = load_i3d("Abuse001_x264")                      # (32, 2048), from i3d_mean/
x = load_i3d("Abuse028_x264", n_segments=32)       # test video averaged into 32 parts
```

Teammates: unzip `features_i3d_mean.zip` from the Drive into `<data dir>/features/`.

## Pipeline runs

What the cluster logs reported for the full dataset (`logs/` is not committed, so the numbers are
copied here). The report cites this table.

| Step | Job | Time | Result |
|---|---|---|---|
| Download check | `verify_download.sh` | | Size and CRC of every file OK. 1900/1900 official videos found; 50 `Normal_Videos_event` videos skipped |
| Frames | `extract_frames.slurm`, 8 CPU tasks | 4:26 to 6:35 min per task | 1900 videos, 0 failed. 17 GB of frames |
| ResNet-18 features | `extract_features.slurm`, 4 GPU tasks, at most 2 at a time | 3:20 to 6:21 min per task | 1900 files |
| I3D download | `download_i3d.slurm` | 5:23 min | SHA-256 OK. 1900/1900 videos, raw and crop-averaged. 9.3 GB raw, 495 MB averaged, 426 MB zipped (`features_i3d_mean.zip`) |

## Licence and citation

UCF-Crime is released for **research use**. Check the terms on the project page before using it
for anything else, and cite:

> Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos.
> *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
