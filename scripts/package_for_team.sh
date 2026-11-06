#!/usr/bin/env bash
# Package the processed data for the team's Google Drive folder.
#
# Makes three files in <data dir>/package/ (or the folder given as first argument):
#   features_resnet18.zip     all ResNet-18 features, one <video_id>.npy per video
#   frames_16_per_video.zip   16 evenly spaced frames per video (to look at the data, not to train)
#   metadata.csv              one row per video (rel_path, class, fps, duration, ...)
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
echo "[1/3] Zipping features..."
rm -f "$OUT_DIR/features_resnet18.zip"
(cd "$DATA_DIR/features" && zip -r -q "$OUT_DIR/features_resnet18.zip" resnet18)

# 2. Frames. Copy 16 frames per video into a temporary folder, zip it, then delete the copy.
echo "[2/3] Sampling and zipping 16 frames per video..."
STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT   # delete the temporary folder even if the script fails
"$PYTHON" -m crimewatch.share sample-frames --frames-dir "$DATA_DIR/frames" \
    --output "$STAGING/frames_16_per_video" --n 16
rm -f "$OUT_DIR/frames_16_per_video.zip"
(cd "$STAGING" && zip -r -q "$OUT_DIR/frames_16_per_video.zip" frames_16_per_video)

# 3. Metadata.
echo "[3/3] Copying metadata.csv..."
cp "$DATA_DIR/metadata.csv" "$OUT_DIR/metadata.csv"

echo "Done. Upload these files to the team-only Drive folder:"
ls -lh "$OUT_DIR"
