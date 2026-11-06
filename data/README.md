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

## Licence and citation

UCF-Crime is released for **research use**. Check the terms on the project page before using it
for anything else, and cite:

> Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos.
> *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
