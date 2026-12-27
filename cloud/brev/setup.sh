#!/usr/bin/env bash
# One-time setup ON THE BREV MACHINE: Miniconda + a conda env "deumodels" with the same package versions as your PC
# (Python 3.11, torch 2.6.0 CUDA 12.4, transformers 4.57.6, datasets 3.6.0, tensorboard, lm-eval).
#
#   usage:  bash ~/DeuModels/cloud/brev/setup.sh            (takes ~5-10 min; safe to run again)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

echo "== GPUs"; nvidia-smi -L

# 1. conda: use the machine's own if it has one, else install Miniconda into ~/miniconda3
if command -v conda >/dev/null; then
  CONDA_BASE=$(conda info --base)
elif [ -x "$HOME/miniconda3/bin/conda" ]; then
  CONDA_BASE="$HOME/miniconda3"
else
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  CONDA_BASE="$HOME/miniconda3"
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"

# 2. the env (Python from conda-forge, which needs no Anaconda terms-of-service prompt)
conda env list | grep -q '^deumodels ' || conda create -y -n deumodels -c conda-forge --override-channels python=3.11
conda activate deumodels

# 3. packages: torch first (CUDA 12.4 build), then everything else the three projects use
pip install -q torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -q -r "$ROOT/requirements_all.txt" tensorboard==2.22.0 lm_eval==0.4.13

# 4. check
python - <<'EOF'
import torch, transformers, datasets
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')
print('transformers', transformers.__version__, '| datasets', datasets.__version__)
EOF
echo "Setup done. Start training:  cd ~/DeuModels && nohup bash cloud/brev/train_all.sh > logs/train_all.log 2>&1 &"
