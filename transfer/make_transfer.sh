#!/usr/bin/env bash
# Copy the project to another PC (USB drive, network share, or a .tar file), with everything training needs and
# nothing that is rebuilt or only local. Run on THIS PC, from anywhere:
#
#   bash transfer/make_transfer.sh /media/usb/DeuModels          # copy into a folder (rsync: re-running only sends changes)
#   bash transfer/make_transfer.sh /media/usb/DeuModels.tar      # one .tar file (no compression: weights and parquet
#                                                                #   files do not compress)
#   DRY=1 bash transfer/make_transfer.sh /tmp/x                  # only list what would be copied, and the total size
#
# Included (about 20 GB): code, launchers, docs, every English dataset (llm, vision, omni), the trained weights in
# out/<mode>/*.pth (start points for the next stages), the frozen encoders in model/pretrained/, the reward model
# internlm2-1_8b-reward/ (agentic RL, GRPO, PPO) and the TensorBoard history in logs/tensorboard/.
# Left out: .hf_datasets_cache/ (rebuilt on first use), checkpoints/ (resume states: only needed to continue an
# interrupted run), eval_out/<mode>/hf/ (transformers copies, rebuilt by bench and the convert
# scripts), the omni test mp3s (eval_out/omni/output_audio/), Python caches and the virtual environment (.venv-deumodels/, made by transfer/setup_uv.sh).
# On the other PC follow doc/RUNBOOK_work_pc.md.
set -euo pipefail
DEST=${1:?usage: make_transfer.sh <destination folder or .tar file>}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="$(basename "$ROOT")"
cd "$ROOT"

EXCLUDES=(
  --exclude '/.hf_datasets_cache/' --exclude '/checkpoints/*/*' --exclude '/eval_out/*/hf/' --exclude '/eval_out/omni/output_audio/'
  --exclude '/.venv-deumodels/' --exclude '__pycache__/' --exclude '*.pyc' --exclude '.cache/'
  --exclude '/logs/*.log' --exclude '/logs/*.sh' --exclude '/logs/done/' --exclude '*.tmp'
)

if [ "${DRY:-0}" = 1 ]; then
  rsync -a --dry-run --stats "${EXCLUDES[@]}" ./ "/tmp/__deumodels_dry_run__/" | grep -E "Number of regular files|Total file size"
  exit 0
fi

if [[ "$DEST" == *.tar ]]; then
  # tar takes the same exclude list (rsync patterns rewritten for tar)
  tar -C "$(dirname "$ROOT")" -cf "$DEST" \
    --exclude="$NAME/.hf_datasets_cache" --exclude="$NAME/checkpoints/*/*" --exclude="$NAME/eval_out/*/hf" \
    --exclude="$NAME/eval_out/omni/output_audio" --exclude="$NAME/.venv-deumodels" --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='.cache' --exclude="$NAME/logs/*.log" --exclude="$NAME/logs/*.sh" --exclude="$NAME/logs/done" --exclude='*.tmp' \
    "$NAME"
  echo "Wrote $DEST ($(du -h "$DEST" | cut -f1)). On the other PC:  tar -xf $(basename "$DEST")   then follow $NAME/doc/RUNBOOK_work_pc.md"
else
  mkdir -p "$DEST"
  # -a keeps times/permissions where the target file system allows it; --partial resumes half-copied files
  rsync -a --partial --info=progress2 "${EXCLUDES[@]}" ./ "$DEST/" || rsync -rt --partial --info=progress2 "${EXCLUDES[@]}" ./ "$DEST/"
  echo "Copied to $DEST ($(du -sh "$DEST" | cut -f1)). On the other PC follow $DEST/doc/RUNBOOK_work_pc.md"
fi
