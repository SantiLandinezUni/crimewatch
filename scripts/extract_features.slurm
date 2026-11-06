#!/bin/bash
#SBATCH --job-name=features           # name shown in squeue and used in the log file names
#SBATCH --partition=gpu               # GPU partition (max 3 days)
#SBATCH --array=0-3%2                 # 4 tasks (0..3), at most 2 running at once (%2) to share the GPUs
#SBATCH --gres=gpu:1                  # 1 GPU per task, any type
#SBATCH --cpus-per-task=8             # 8 cores to decode JPEGs (the slow part) for the GPU
#SBATCH --mem=16G                     # RAM per task
#SBATCH --time=02:00:00               # max time per task (my estimate with a margin, not measured)
#SBATCH --output=logs/%x_%A_%a.out    # log: logs/features_<array job id>_<task number>.out

# Cache ResNet-18 features of every frame folder: <data dir>/features/resnet18/<video_id>.npy.
# Needs the frames (extract_frames.slurm) and the weights downloaded on the login node first:
#     python -m crimewatch.features --download-weights
# Re-running is safe: videos with a .npy already are skipped. From the project root:
#     sbatch scripts/extract_features.slurm
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

NUM_SHARDS=4   # number of tasks in --array above

python -m crimewatch.features \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$NUM_SHARDS" \
    --num-workers "$SLURM_CPUS_PER_TASK" --batch-size 256
