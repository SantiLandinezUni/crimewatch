#!/usr/bin/env bash
# Shared setup for every SLURM job of the project (not for your login shell). Each job script does
#     set -euo pipefail
#     source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"
# so always submit jobs from the project root:  cd ~/crimewatch && sbatch scripts/<job>.slurm

# SLURM runs a copy of the job script from its own folder, so "$0" does not point into the repo.
# SLURM_SUBMIT_DIR is the folder where you typed sbatch, i.e. the project root.
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# New files are private by default: the "Students" group is probably every student on the cluster.
# Teammates still get read access to new frames/features through the default ACLs (README, "Sharing data").
umask 077

# Keep the cluster's EESSI Python packages and any `pip install --user` packages out of our env.
unset PYTHONPATH
export PYTHONNOUSERSITE=1

# conda's activation scripts read variables that may be unset, so relax `set -u` for this one line.
set +u
source "$HOME/miniforge3/bin/activate" crimewatch
set -u

# Videos, frames and features live outside the repo (see crimewatch.config). Teammates read Santi's copy.
export CRIMEWATCH_DATA_DIR="${CRIMEWATCH_DATA_DIR:-/home/slandinez/crimewatch_data}"

# The nodes have 512 cores: without this, PyTorch/NumPy would start one thread per core of the node
# instead of using only the cores SLURM gave us.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | python: $(command -v python) | data: $CRIMEWATCH_DATA_DIR"
