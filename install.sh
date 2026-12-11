#!/usr/bin/env bash
# SRE-Avatar install (Linux): conda env, then install.py inside it. Arguments go to install.py:
#     ./install.sh                   full pipeline (preprocess, avatar training, viewer)
#     ./install.sh --viewer_only     only the viewer
#     ./install.sh --steps check     see: python install.py --help
# Needs conda, git, a C++ compiler and the CUDA toolkit matching the env's torch.
# Env name: $SREAVATAR_ENV (default "sreavatar"); created if missing, from environment.yml (full) or with
# Python 3.10 only (--viewer_only).
set -euo pipefail
cd "$(dirname "$0")"

ENV_NAME=${SREAVATAR_ENV:-sreavatar}
command -v conda >/dev/null || { echo "conda not found. Install Anaconda/Miniconda first." >&2; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "creating conda env \"$ENV_NAME\""
    if [[ " $* " == *" --viewer_only "* ]]; then
        conda create -y -n "$ENV_NAME" python=3.10
    else
        conda env create -n "$ENV_NAME" -f environment.yml
    fi
fi
set +u # the env's activate.d scripts (binutils, gcc) read unset variables such as ADDR2LINE
conda activate "$ENV_NAME"
set -u
echo "using conda env: $CONDA_DEFAULT_ENV"

python install.py "$@"
echo
echo "install done. Next:  conda activate $ENV_NAME"
