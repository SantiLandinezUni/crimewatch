#!/bin/bash
#SBATCH --job-name=merge_metadata     # name shown in squeue and used in the log file name
#SBATCH --partition=cpu               # CPU partition (default)
#SBATCH --cpus-per-task=1             # joining 8 small CSVs needs one core
#SBATCH --mem=2G                      # 2 GB of RAM
#SBATCH --time=00:10:00               # takes seconds; 10 minutes is a safe limit
#SBATCH --output=logs/%x_%j.out       # log: logs/merge_metadata_<job id>.out

# Join the 8 metadata_shard*.csv files of extract_frames.slurm into <data dir>/metadata.csv and
# check every rel_path against the official split files. Submit it after the frames job:
#     sbatch --dependency=afterok:<frames job id> scripts/merge_metadata.slurm
# afterok = start only if ALL frames tasks succeeded. If one failed, re-run it, then submit this alone.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

python -m crimewatch.frames --merge
echo "Videos in metadata.csv (expected 1900): $(( $(wc -l < "$CRIMEWATCH_DATA_DIR/metadata.csv") - 1 ))"
