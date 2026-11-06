#!/bin/bash
#SBATCH --job-name=train_mil          # name shown in squeue and used in the log file name
#SBATCH --partition=gpu               # GPU partition (max 3 days)
#SBATCH --gres=gpu:1                  # 1 GPU of any type (rtx6000ada or Blackwell rtx6000bb)
#SBATCH --cpus-per-task=4             # cores for the DataLoader workers that prepare batches for the GPU
#SBATCH --mem=16G                     # RAM for the job
#SBATCH --time=04:00:00               # max run time: raise it only after a short test run
#SBATCH --output=logs/%x_%j.out       # log: logs/train_mil_<job id>.out

# Template for Fede: train the MIL model (crimewatch.train_mil) on one GPU. From the project root of your own clone:
#     sbatch scripts/train_mil.slurm
# Data comes from Santi's shared copy (CRIMEWATCH_DATA_DIR in scripts/cluster_env.sh); results and
# checkpoints are written to results/ in your clone. Do a quick run first (--max-videos / --subset).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

# TODO(Fede): replace with your real command and hyperparameters (e.g. --epochs, --lr, --batch-size).
# If your script has a DataLoader option, pass --num-workers "$SLURM_CPUS_PER_TASK".
python -m crimewatch.train_mil
