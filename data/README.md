# Data: UCF-Crime

The videos are **never committed** to git (about 100 GB, and the dataset is not ours to redistribute).
Each teammate downloads them locally. Only the small split/annotation `.txt` files in `annotations/`
and the split CSVs in `splits/` are committed.

## Where to download

- Project page: <https://www.crcv.ucf.edu/projects/real-world/>
- Dropbox (download in parts): <https://www.dropbox.com/sh/75v5ehq4cdg5g5g/AABvnJSwZI7zXb8_myBA0CLHa?dl=0>

## What we need

| Archive / file | Put it in |
|---|---|
| `Anomaly-Videos-Part-1` … `Anomaly-Videos-Part-4` (13 crime classes) | `data/raw/` |
| `Training-Normal-Videos-Part-1`, `Training-Normal-Videos-Part-2` | `data/raw/` |
| `Testing_Normal_Videos` | `data/raw/` |
| Split and temporal-annotation `.txt` files (`Anomaly_Train.txt`, `Anomaly_Test.txt`, temporal annotations) | `data/annotations/` |

> **Warning.** The `Anomaly_Train.txt` inside the zip is corrupted. Use the **standalone**
> `Anomaly_Train.txt` file from the Dropbox folder instead.

`Normal_Videos_for_Event_Recognition` is probably **not** needed (to be confirmed with the dataset's ReadMe).

On the cluster, put the videos in `$CRIMEWATCH_DATA_DIR/raw/` instead of `data/raw/`
(see `src/crimewatch/config.py`). The annotation files always stay in the repo's `data/annotations/`.

## Folder layout

```
data/
├── annotations/   official split + temporal annotation .txt files (committed)
├── splits/        train.csv, val.csv, test.csv (committed, built by crimewatch.splits)
├── raw/           videos (gitignored)
├── frames/        JPEGs at 2 fps, 224x224 (gitignored, built by crimewatch.frames)
└── features/      ResNet-18 and I3D features (gitignored, built by crimewatch.features)
```

## Licence and citation

UCF-Crime is released for **research use**. Check the terms on the project page before using it
for anything else, and cite:

> Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos.
> *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
