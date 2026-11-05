#!/usr/bin/env bash
#SBATCH --job-name=verify_zip         # name shown in squeue and used in the log file name
#SBATCH --partition=cpu               # CPU partition (default)
#SBATCH --cpus-per-task=1             # unzip -t uses one core
#SBATCH --mem=2G                      # 2 GB of RAM
#SBATCH --time=02:00:00               # reading and checking 103 GB takes a while
#SBATCH --output=logs/%x_%j.out       # log: logs/verify_zip_<job id>.out

# Check the downloaded UCF_Crimes.zip before extracting anything. From the project root:
#     sbatch scripts/verify_download.sh                  # as a job (recommended: reads all 103 GB)
#     bash scripts/verify_download.sh /path/to/zip       # directly, with the env active
# 1. the size is exactly what UCF's server announced, 2. every file in the zip passes its CRC
# checksum, 3. the videos map to the rel_paths of OUR data/annotations/Anomaly_Train.txt and
# Anomaly_Test.txt (the zip's own Anomaly_Train.txt is corrupted and is never used).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/cluster_env.sh"

EXPECTED_SIZE=102957372377
ZIP="${1:-$CRIMEWATCH_DATA_DIR/zips/UCF_Crimes.zip}"

echo "[1/3] Size of $ZIP"
SIZE=$(stat -c %s "$ZIP")   # file size in bytes (Linux stat; on a Mac it would be stat -f %z)
if [ "$SIZE" != "$EXPECTED_SIZE" ]; then
    echo "WRONG SIZE: $SIZE bytes, expected $EXPECTED_SIZE. Is wget still running? (tail ~/crimewatch_data/zips/nohup.out)"
    exit 1
fi
echo "OK: $SIZE bytes"

echo "[2/3] Testing every file in the zip (CRC check, without extracting)..."
if command -v unzip >/dev/null; then
    unzip -tq "$ZIP"   # -t: test, -q: print only the summary; fails if any file is damaged
else
    # No unzip on this node: Python's zipfile does the same check (testzip returns the first bad file).
    python -c "import sys, zipfile; bad = zipfile.ZipFile(sys.argv[1]).testzip(); print(f'CORRUPTED: {bad}' if bad else 'No errors found'); sys.exit(bad is not None)" "$ZIP"
fi

echo "[3/3] Layout and match with data/annotations/Anomaly_Train.txt + Anomaly_Test.txt"
python -m crimewatch.frames --check-zip "$ZIP"
