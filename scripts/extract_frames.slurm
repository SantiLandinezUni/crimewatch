#!/bin/bash
#SBATCH --job-name=frames             # name shown in squeue and used in the log file names
#SBATCH --partition=cpu               # CPU partition (default, max 7 days)
#SBATCH --array=0-7                   # 8 tasks numbered 0..7 run in parallel; must match NUM_SHARDS below
#SBATCH --cpus-per-task=8             # 8 cores per task = 8 videos (ffmpeg processes) at a time
#SBATCH --mem=16G                     # RAM per task; ffmpeg on 320x240 video needs little
#SBATCH --time=06:00:00               # max time per task (my estimate with a margin; modest = starts sooner)
#SBATCH --output=logs/%x_%A_%a.out    # log: logs/frames_<array job id>_<task number>.out

# Turn the videos in UCF_Crimes.zip into 2 fps 224x224 JPEG frames, 8 tasks in parallel.
# Each task takes the videos whose name hashes to its number (crimewatch.utils.shard_items), copies
# each one out of the zip only when its turn comes, and deletes the copy once its frames are saved
# (--delete-raw). So raw/ never holds more than a few videos per task and the zip is never fully
# unzipped. Only videos in our Anomaly_Train/Test.txt are taken (Normal_Videos_event is skipped).
# Re-running is safe: finished videos are skipped. From the project root:
#     JID=$(sbatch --parsable scripts/extract_frames.slurm)          # --parsable prints only the job id
#     sbatch --dependency=afterok:$JID scripts/merge_metadata.slurm  # merge once all 8 tasks succeed
# Re-run a single failed task (e.g. task 3):  sbatch --array=3 scripts/extract_frames.slurm
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

NUM_SHARDS=8   # number of tasks in --array above (written here, so re-running one task keeps 8 shards)
ZIP="$CRIMEWATCH_DATA_DIR/zips/UCF_Crimes.zip"   # read only, never modified; delete it by hand at the end

python -m crimewatch.frames --zip "$ZIP" \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$NUM_SHARDS" \
    --workers "$SLURM_CPUS_PER_TASK" --delete-raw
