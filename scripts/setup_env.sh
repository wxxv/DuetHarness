#!/bin/bash
# Build the DuetHarness conda environment: WebShop runtime + training loop, one env.
#
# Nothing here needs a GPU. Tinker runs its compute remotely, and WebShop's
# top-level `import torch` is only ever reached behind `get_image=1`, which the
# text environment never sets. So torch comes from the CPU index, and it goes in
# first: once torch>=2.10 is present, tinker-cookbook's resolver leaves it alone
# instead of pulling the multi-GB CUDA wheel from PyPI.
#
# tinker-cookbook also goes in before the pyserini extras because it caps
# transformers at <=5.5.4, while pyserini only needs transformers to be
# importable. Installing it later would mean downloading a newer transformers
# and then downgrading it.
#
# pyserini 0.17.0 ships a py3-none-any wheel carrying the Anserini/Lucene 8 fat
# jar; installing it with --no-deps keeps the official BM25 index behaviour while
# skipping abandoned deps (nmslib, lightgbm) that no longer build on Python 3.12.
#
# No `set -u`: conda-forge's openjdk activation hook reads unbound variables.
set -eo pipefail

ENV_NAME=${ENV_NAME:-duet}
CONDA_ROOT=${CONDA_ROOT:-$HOME/anaconda3}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda deactivate 2>/dev/null || true

if conda env list | grep -qE "^${ENV_NAME}\s"; then
  echo "[skip] conda env $ENV_NAME exists"
else
  conda create -y -n "$ENV_NAME" -c conda-forge python=3.12 openjdk=11
fi

conda activate "$ENV_NAME"

# conda ships pip 22.x, which crashes on Python 3.12 (pkgutil.ImpImporter).
python -m ensurepip --upgrade >/dev/null
python -m pip install -q --upgrade pip setuptools wheel

python -m pip install -q "torch>=2.10" --index-url https://download.pytorch.org/whl/cpu

# Training loop. Brings transformers 5.5.4, which the WebShop side then reuses.
python -m pip install -q tinker-cookbook

# WebShop runtime + data pipeline. selenium is never driven here, but
# `web_agent_site.envs.__init__` imports the browser environment alongside the
# text one, so it has to be importable.
python -m pip install -q \
  numpy pandas scipy scikit-learn tqdm rich \
  pyjnius \
  "clean-text" rank_bm25 thefuzz beautifulsoup4 lxml \
  flask werkzeug \
  gymnasium \
  spacy \
  huggingface_hub gdown \
  selenium

# Anserini/Lucene bindings, without the unbuildable transitive deps
python -m pip install -q --no-deps pyserini==0.17.0
# ... but pyserini.search.lucene still imports these at module load time.
python -m pip install -q faiss-cpu sentencepiece onnxruntime

# The pyserini wheel also drops its own `tests` package at the top level of
# site-packages, where it shadows any project's tests/ directory.
python - <<'PY'
import shutil, sysconfig
from pathlib import Path

stray = Path(sysconfig.get_paths()["purelib"]) / "tests"
if (stray / "test_collection.py").exists():
    shutil.rmtree(stray)
    print("removed stray pyserini tests package from", stray.parent)
PY

python -m pip install -q \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

# Env service, its HTTP client, the test runner, and the linter.
python -m pip install -q fastapi "uvicorn[standard]" httpx pytest pytest-asyncio ruff

python -m pip install -q -e "$REPO_ROOT"

python - <<'EOF'
import sys

print("python", sys.version.split()[0])

# WebShop half
import jnius_config, spacy, torch, flask, gymnasium
from pyserini.search.lucene import LuceneSearcher
spacy.load("en_core_web_sm")
print("torch", torch.__version__)
print("pyserini LuceneSearcher ok")

# Training half
import tinker
import transformers
from tinker_cookbook import model_info

print("transformers", transformers.__version__)
print("tinker", tinker.__version__)
for name in ("Qwen/Qwen3.5-9B", "Qwen/Qwen3-8B"):
    print(name, "-> renderer", model_info.get_recommended_renderer_name(name))
EOF

cat <<'EOF'

Next: export your Tinker key so the loop can reach the service.

    export TINKER_API_KEY=...        # from https://tinker-console.thinkingmachines.ai

or write it to .env at the repo root (git-ignored):

    echo 'TINKER_API_KEY=...' >> .env

Then verify end to end:

    conda activate duet
    python -m duet.scripts.check_tinker
EOF
