#!/usr/bin/env bash
# Package the processed data for the team's Google Drive folder.
#
# Makes these files in <data dir>/package/ (or the folder given as first argument):
#   features_resnet18.zip     all ResNet-18 features, one <video_id>.npy per video
#   frames_16_per_video.zip   16 evenly spaced frames per video (to look at the data, not to train)
#   metadata.csv              one row per video (rel_path, class, fps, duration, ...)
#   features_i3d_mean.zip     I3D features averaged over the 10 crops, float16, ~0.5 GB (only if
#                             features/i3d_mean exists: download_i3d.slurm). The raw 10-crop features/i3d
#                             (~10 GB) stay on the cluster and are never packaged.
#
# Usage (from the project root, conda env "crimewatch" active):
#   bash scripts/package_for_team.sh                 # uses data/ (or $CRIMEWATCH_DATA_DIR)
#   bash scripts/package_for_team.sh /some/folder    # write the zips somewhere else
#
# PRIVACY AND LICENCE: upload only to the TEAM-ONLY Drive folder and keep sharing restricted to the
# six of us (no "anyone with the link"). The footage shows real people, the frames are NOT face-blurred,
# and UCF-Crime is for research use only: it is not ours to redistribute. Never put these frames in
# slides or the app without crimewatch.privacy.blur_faces.

set -euo pipefail   # stop at the first error, at undefined variables, and at errors inside pipes

PYTHON="${PYTHON:-python}"   # the tests point this at the env's python
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${CRIMEWATCH_DATA_DIR:-$PROJECT_ROOT/data}"   # same rule as crimewatch.config
OUT_DIR="${1:-$DATA_DIR/package}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"   # absolute path, because we cd into other folders below

# Check that everything we need exists before starting.
command -v zip >/dev/null || { echo "zip is not installed. Run: conda install -n crimewatch -c conda-forge zip (or update the env: conda env update -f environment.yml --prune)"; exit 1; }
for path in "$DATA_DIR/features/resnet18" "$DATA_DIR/frames" "$DATA_DIR/metadata.csv"; do
    [ -e "$path" ] || { echo "Missing $path: run crimewatch.frames, --merge and crimewatch.features first"; exit 1; }
done

# 1. Features. "cd" first so the zip contains resnet18/<video_id>.npy, not the full cluster path.
echo "[1/4] Zipping features..."
rm -f "$OUT_DIR/features_resnet18.zip"
(cd "$DATA_DIR/features" && zip -r -q "$OUT_DIR/features_resnet18.zip" resnet18)

# 2. Frames. Copy 16 frames per video into a temporary folder, zip it, then delete the copy.
echo "[2/4] Sampling and zipping 16 frames per video..."
STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT   # delete the temporary folder even if the script fails
"$PYTHON" -m crimewatch.share sample-frames --frames-dir "$DATA_DIR/frames" \
    --output "$STAGING/frames_16_per_video" --n 16
rm -f "$OUT_DIR/frames_16_per_video.zip"
(cd "$STAGING" && zip -r -q "$OUT_DIR/frames_16_per_video.zip" frames_16_per_video)

# 3. Metadata.
echo "[3/4] Copying metadata.csv..."
cp "$DATA_DIR/metadata.csv" "$OUT_DIR/metadata.csv"

# 4. Crop-averaged I3D features, optional so the script still works before the I3D download.
#    The zip contains i3d_mean/train/<video_id>_i3d.npy and i3d_mean/test/<video_id>_i3d.npy.
rm -f "$OUT_DIR/features_i3d_mean.zip"
if [ -d "$DATA_DIR/features/i3d_mean" ]; then
    echo "[4/4] Zipping crop-averaged I3D features..."
    (cd "$DATA_DIR/features" && zip -r -q "$OUT_DIR/features_i3d_mean.zip" i3d_mean)
else
    echo "[4/4] No $DATA_DIR/features/i3d_mean (run scripts/download_i3d.slurm first): skipped"
fi

echo "Done. Upload these files to the team-only Drive folder:"
ls -lh "$OUT_DIR"
