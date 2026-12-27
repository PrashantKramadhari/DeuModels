#!/usr/bin/env bash
# Download the trained weights and the logs (incl. TensorBoard) from the Brev machine. Run this on YOUR PC; safe to
# run while training is still going (you get whatever has been saved so far, and rsync only fetches changed files).
#
#   usage:  cloud/brev/pull.sh <ssh-host> [remote-folder]
#
# Everything lands in ../cloud_results/ (next to the project, outside it), which mirrors the remote layout, so your
# local out/ and logs/ are never overwritten:
#   cloud_results/out/llm/       pretrain_768.pth, full_sft_768.pth, dpo_768.pth, lora_medical_768.pth, dllm_768.pth
#   cloud_results/out/vision/    pretrain_vlm_768.pth, sft_vlm_768.pth
#   cloud_results/out/omni/      sft_t2a_768.pth, sft_a2a_proj_768.pth, sft_omni_768.pth
#   cloud_results/logs/          train_all.log, cloud_<stage>.log, tensorboard/
# View the cloud curves:  tensorboard --logdir ../cloud_results/logs/tensorboard
# To use a cloud weight locally, copy it into out/<mode>/ (e.g. cp ../cloud_results/out/llm/full_sft_768.pth out/llm/).
# Resume states (checkpoints/<mode>/, ~0.8 GB each, only needed to continue a stage) need WITH_CKPT=1.
set -euo pipefail
HOST=${1:?usage: pull.sh <ssh-host> [remote-folder]}
SRC=${2:-DeuModels}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DST="$(dirname "$ROOT")/cloud_results"
for m in llm vision omni; do
  mkdir -p "$DST/out/$m"
  rsync -a --partial --exclude '.cache/' --exclude 'hf/' "$HOST:$SRC/out/$m/" "$DST/out/$m/" || true
  if [ "${WITH_CKPT:-0}" = 1 ]; then
    mkdir -p "$DST/checkpoints/$m"; rsync -a --partial "$HOST:$SRC/checkpoints/$m/" "$DST/checkpoints/$m/" || true
  fi
done
mkdir -p "$DST/logs"; rsync -a --partial --exclude 'setup.log' "$HOST:$SRC/logs/" "$DST/logs/" || true
echo "[$(date '+%F %T')] pulled into $DST"
