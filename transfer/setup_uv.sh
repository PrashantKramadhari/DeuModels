#!/usr/bin/env bash
# Set up the DeuModels environment with uv (no conda needed). Run from anywhere:
#   bash transfer/setup_uv.sh
# Creates .venv-deumodels/ in the project folder with Python 3.11, PyTorch 2.6.0 (CUDA 12.4) and every package the three projects use.
# Needs an NVIDIA driver that supports CUDA 12.4 or newer (check with: nvidia-smi).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# 1. uv itself (skip if already installed)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Python 3.11 in a project-local virtual environment
# kept if it already exists, so running this script again only installs what is missing
[ -x .venv-deumodels/bin/python ] || uv venv --python 3.11 .venv-deumodels
VENV_PY="$ROOT/.venv-deumodels/bin/python"

# a download that fails on a network hiccup is retried (twice, 20 s apart) before the script gives up;
# running the whole script again afterwards also works: it only installs what is still missing
retry() { local n; for n in 1 2 3; do "$@" && return 0; [ $n -lt 3 ] && { echo "== download failed, retrying in 20 s ($n/2)"; sleep 20; }; done
          echo "== still failing: check the internet connection, then run this script again"; return 1; }

# 3. torch first, from the CUDA 12.4 index (same build as the trained models)
retry uv pip install --python "$VENV_PY" torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124

# 4. everything else; constraints.txt stops any package from replacing torch
retry uv pip install --python "$VENV_PY" -r requirements_all.txt tensorboard==2.22.0 lm_eval==0.4.13 \
  -c transfer/constraints.txt

# 5. check
"$VENV_PY" - <<'PY'
import torch, transformers, datasets
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(),
      '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')
print('transformers', transformers.__version__, '| datasets', datasets.__version__)
PY
echo "Done. The launchers (./launch_llm.sh, ./launch_vision.sh, ./launch_omni.sh) use .venv-deumodels automatically."
echo "For other commands:  source .venv-deumodels/bin/activate"
