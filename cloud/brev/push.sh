#!/usr/bin/env bash
# Upload the code, the English data and the encoder models to a Brev GPU machine. Run this on YOUR PC.
#
#   usage:  cloud/brev/push.sh <ssh-host> [remote-folder]        e.g.  cloud/brev/push.sh deumodels-h100
#
# <ssh-host> is the instance name: after `brev refresh`, `ssh <instance-name>` works and so does this script.
# The remote folder defaults to ~/DeuModels. rsync only sends what changed, so running it again is cheap and resumes an
# interrupted upload.
#
# What is NOT uploaded: the HF datasets cache (rebuilt on the machine), the 3.2 GB reward model (only GRPO/PPO/agent
# RL need it: add WITH_REWARD=1), local checkpoints and weights (the cloud run starts fresh), logs, results, caches.
# The Chinese archive lives outside the project (../zh_archive), so it is never uploaded. About 15 GB goes up.
set -euo pipefail
HOST=${1:?usage: push.sh <ssh-host> [remote-folder]}
DEST=${2:-DeuModels}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

# rsync must exist on both ends
ssh "$HOST" 'command -v rsync >/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq rsync)'

EXCLUDES=(
  --exclude '/.hf_datasets_cache/' --exclude '/out/*/*' --exclude '/checkpoints/*/*' --exclude '/logs/' --exclude '/results/'
  --exclude '__pycache__/' --exclude '.cache/' --exclude '*.pyc' --exclude '/.venv-deumodels/'
)
[ "${WITH_REWARD:-0}" = 1 ] || EXCLUDES+=(--exclude '/internlm2-1_8b-reward/')

# -a keep times/permissions, -H keep hard links, --partial resume half-sent files
rsync -aH --partial --info=progress2 "${EXCLUDES[@]}" ./ "$HOST:$DEST/"
echo "Uploaded to $HOST:~/$DEST. Next, on the machine:  bash ~/$DEST/cloud/brev/setup.sh"
