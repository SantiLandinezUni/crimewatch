"""Checks on scripts/: every shell and SLURM script has valid bash syntax and explains its #SBATCH lines.

These tests never run the scripts (that needs the cluster), they only read them.
"""

import shutil
import subprocess

import pytest

from crimewatch import config

SCRIPTS_DIR = config.PROJECT_ROOT / "scripts"
SCRIPTS = sorted(SCRIPTS_DIR.glob("*.sh")) + sorted(SCRIPTS_DIR.glob("*.slurm"))
SLURM_SCRIPTS = [s for s in SCRIPTS if "#SBATCH" in s.read_text()]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(script):
    # bash -n reads the whole script and reports syntax errors without running any command.
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("script", SLURM_SCRIPTS, ids=lambda p: p.name)
def test_every_sbatch_line_has_a_comment(script):
    lines = [line for line in script.read_text().splitlines() if line.startswith("#SBATCH")]
    unexplained = [line for line in lines if "#" not in line[len("#SBATCH"):]]
    assert unexplained == []


@pytest.mark.parametrize("script", SLURM_SCRIPTS, ids=lambda p: p.name)
def test_every_job_sets_partition_time_and_log(script):
    text = script.read_text()
    for option in ("--partition=", "--time=", "--output=logs/"):
        assert f"#SBATCH {option}" in text, f"{script.name} has no {option}"
