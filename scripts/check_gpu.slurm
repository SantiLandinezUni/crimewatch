#!/bin/bash
#SBATCH --job-name=check_gpu          # name shown in squeue and used in the log file name
#SBATCH --partition=gpu               # GPU partition (max 3 days)
#SBATCH --gres=gpu:1                  # 1 GPU of any type; force a type with --gres=gpu:rtx6000bb:1
#SBATCH --cpus-per-task=2             # 2 CPU cores are plenty for this test
#SBATCH --mem=4G                      # 4 GB of RAM
#SBATCH --time=00:10:00               # stop after 10 minutes (short jobs start sooner)
#SBATCH --output=logs/%x_%j.out       # log: logs/check_gpu_<job id>.out (output and errors)

# Check that a GPU node works with our conda env. From the project root:
#     sbatch scripts/check_gpu.slurm                            # any GPU
#     sbatch --gres=gpu:rtx6000bb:1 scripts/check_gpu.slurm     # a Blackwell GPU
# The job FAILS (exit code 1) if PyTorch cannot use the GPU.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

echo "Host: $(hostname)"
nvidia-smi   # GPU model, driver, and the highest CUDA version the driver supports

python - <<'PY'
import time
import urllib.request

import torch

from crimewatch.utils import get_device

print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)  # None = CPU-only build
print("torch.cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()  # GPU work is asynchronous: wait for it before timing
    start = time.perf_counter()
    y = x @ x
    torch.cuda.synchronize()
    print(f"4096x4096 matmul on the GPU: {time.perf_counter() - start:.3f} s, finite: {torch.isfinite(y).all().item()}")
print("crimewatch get_device():", get_device())

# Do compute nodes have internet? If not, everything (weights, packages) must be downloaded on the login node.
for url in ["https://pypi.org", "https://github.com"]:
    try:
        urllib.request.urlopen(url, timeout=10)
        print("internet:", url, "reachable")
    except Exception as err:
        print("internet:", url, "NOT reachable", f"({type(err).__name__})")

if not torch.cuda.is_available():
    raise SystemExit("No usable GPU: see 'Running on the IE cluster' in the README")
PY
