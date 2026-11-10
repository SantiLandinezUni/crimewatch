#!/bin/bash
#SBATCH --job-name=download_i3d       # name shown in squeue and used in the log file name
#SBATCH --partition=cpu               # CPU partition (default): downloading needs no GPU
#SBATCH --cpus-per-task=2             # curl + sha256sum/unzip; more cores would not help
#SBATCH --mem=4G                      # crop averaging loads one video at a time (1 h of video = ~0.6 GB)
#SBATCH --time=03:00:00               # ~10 GB download + checks + unzip (my estimate with a margin, not measured)
#SBATCH --output=logs/%x_%j.out       # log: logs/download_i3d_<job id>.out

# Download the 10-crop I3D features of UCF-Crime for the MIL model, unpack them into
#     <data dir>/features/i3d/{train,test}/<video_id>_i3d.npy
# and make the small crop-averaged copy features/i3d_mean/ that package_for_team.sh shares.
# Source, shapes and licence: data/README.md, "I3D features". The compute nodes have internet.
#
# Resumable: a finished split (its folder exists) is skipped, and an interrupted download continues
# where it stopped (curl -C -). Just re-submit after a failure. From the project root:
#     sbatch scripts/download_i3d.slurm
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

# Third-party copy of RTFM's features (RTFM's own links are dead). We pin one exact commit, and the
# SHA-256 checksum (a fingerprint of the file) proves we got exactly that file, complete and unchanged.
REPO="jinmang2/ucf_crime_tencrop_i3d_seg32"
COMMIT="79a6542a44a09b377bafb7cf596230e0703b0b8d"   # branch "authors"
declare -A SIZE=([train]=4220942192 [test]=5704494592)
declare -A SHA256=(
    [train]=642ff1e868e1291be32a31085a0c9e9b12444b45eebaa622d84396c41f7175f4
    [test]=16be05bbb0f52d24ee929524b92fb5cd4a571a564bf121571dff7dc0e93e6cb2
)

I3D_DIR="$CRIMEWATCH_DATA_DIR/features/i3d"
ZIPS="$I3D_DIR/zips"
mkdir -p "$ZIPS"

for split in train test; do
    if [ -d "$I3D_DIR/$split" ]; then
        echo "[$split] already unpacked in $I3D_DIR/$split, skipped"
        continue
    fi
    part="$ZIPS/$split.zip.part"   # ".part" until the checksum is OK

    # 1. Download (or continue). Skip curl when the file is already complete: on a complete file
    #    some curl versions report an error instead of doing nothing.
    if [ "$(stat -c %s "$part" 2>/dev/null || echo 0)" != "${SIZE[$split]}" ]; then
        echo "[$split] downloading ${SIZE[$split]} bytes..."
        curl -L --fail --retry 5 --retry-delay 30 -C - -o "$part" \
            "https://huggingface.co/datasets/$REPO/resolve/$COMMIT/$split.zip"
    fi

    # 2. Check the fingerprint. A wrong one means a corrupted download: delete it so the next run starts over.
    echo "[$split] checking SHA-256..."
    if ! echo "${SHA256[$split]}  $part" | sha256sum -c -; then
        rm -f "$part"
        echo "[$split] checksum mismatch: deleted the download, re-submit the job"
        exit 1
    fi

    # 3. Unpack into a temporary folder, then rename it, so a killed job never leaves half a folder.
    #    Python's zipfile (-I: ignore the current folder) is always in the env; unzip may not be on the nodes.
    echo "[$split] unpacking..."
    rm -rf "$I3D_DIR/$split.tmp"
    python -I -m zipfile -e "$part" "$I3D_DIR/$split.tmp"
    mv "$I3D_DIR/$split.tmp" "$I3D_DIR/$split"
    rm -f "$part"   # frees ~5 GB; the folder exists now, so it is never downloaded again
    echo "[$split] $(ls "$I3D_DIR/$split" | wc -l) files"
done
rmdir "$ZIPS" 2>/dev/null || true

# 4. The small copy for the team, then check both folders against our 1900 official videos.
python -m crimewatch.features --export-i3d-mean
python -m crimewatch.features --check-i3d raw
python -m crimewatch.features --check-i3d mean
du -sh "$I3D_DIR" "$CRIMEWATCH_DATA_DIR/features/i3d_mean"
