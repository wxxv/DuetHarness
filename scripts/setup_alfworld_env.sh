#!/bin/bash
# Build the ALFWorld conda environment: the TextWorld runtime, on its own.
#
# Separate from `duet` on purpose. The training half's env is a tuned
# arrangement -- torch from the CPU index, tinker-cookbook capping transformers,
# pyserini installed --no-deps -- and the WebShop results in runs/ were produced
# under it. alfworld pulls textworld, jericho, spacy 3.8 and numpy 2.4, so
# installing it there would risk a working, already-paid-for setup to save an
# HTTP boundary that the WebShop env service already established the pattern for.
#
# `-c conda-forge` is required, not cosmetic: the default anaconda channels
# cannot satisfy the python pin against the conda-forge packages already
# installed in this base, and fail with a wall of unsatisfiable dependency lines.
#
# Python 3.12, same as `duet`. alfworld builds jericho and fast-downward from
# source, which is why 3.11 looked like the safer guess -- but both build fine on
# 3.12, and matching `duet` is what lets the repo be installed with `-e .` here
# too (pyproject pins requires-python >=3.12) instead of reaching the shared
# modules through PYTHONPATH.
#
# No GPU, no ai2thor, no MaskRCNN detector: we only ever run AlfredTWEnv, so the
# `full` and `vis` extras (which pin ai2thor==2.1.0 and werkzeug==2.0.3) stay out.
set -eo pipefail

ENV_NAME=${ENV_NAME:-alfworld}
CONDA_ROOT=${CONDA_ROOT:-$HOME/anaconda3}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda deactivate 2>/dev/null || true

if conda env list | grep -qE "^${ENV_NAME}\s"; then
  echo "[skip] conda env $ENV_NAME exists"
else
  conda create -y -n "$ENV_NAME" -c conda-forge python=3.12
fi

conda activate "$ENV_NAME"

python -m ensurepip --upgrade >/dev/null
python -m pip install -q --upgrade pip setuptools wheel

# Brings textworld 1.7.0 (with the pddl extra), jericho and fast-downward.
python -m pip install -q "alfworld==0.4.2"

# The env service and its test runner. httpx is the client side, which lives in
# `duet`, but the live service tests import it from here too.
python -m pip install -q fastapi "uvicorn[standard]" httpx pytest pytest-asyncio ruff

# duet.config and duet.envs.alfworld.tasks are stdlib-only and shared verbatim by
# both envs, which is what keeps the two halves from drifting on task identity.
python -m pip install -q -e "$REPO_ROOT"

python - <<'EOF'
import sys

print("python", sys.version.split()[0])

import textworld
import textworld.gym  # noqa: F401

# The version lives in alfworld.info; the package root does not export it.
from alfworld.info import __version__ as alfworld_version
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos  # noqa: F401

print("alfworld", alfworld_version)
print("textworld", textworld.__version__)

from duet.envs.alfworld.tasks import load_split

tasks = load_split("valid")
print(f"frozen valid split: {len(tasks)} games, first game_index={tasks[0].goal_index}")
print("game file present:", tasks[0].game_path.exists())
EOF

cat <<'EOF'

ALFWORLD_DATA must point at the extracted tree for alfworld's own imports to
resolve; the env service sets it, but a bare probe needs it exported:

    conda activate alfworld
    export ALFWORLD_DATA=$PWD/data/alfworld/raw
    python scripts/probe_alfworld_env.py --split train_rl --index 0 --walkthrough
EOF
