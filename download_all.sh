#!/usr/bin/env bash
# Rebuild everything that comes from HuggingFace, on a PC that does NOT have a copy of this project's data.
# A copy made with transfer/make_transfer.sh already contains all of it: do not run this there.
#
#   ./download_all.sh              frozen encoders + original datasets, then the English training data
#   FULL=1 ./download_all.sh       also the large full-size originals (~40 GB more)
#   WITH_AUTHOR=1 ./download_all.sh   also the original author's trained weights (Chinese tokenizer: they cannot be
#                                  used with this project's English tokenizer; for comparison only)
#
# Where things go:
#   model/pretrained/          frozen encoders (SigLIP2 image encoder, SenseVoice speech encoder, Mimi audio codec,
#                              CAM++ speaker model) used by the vision and omni models
#   ../zh_archive/<mode>/      the original, mostly Chinese datasets (and author weights), OUTSIDE the project
#   dataset/<mode>/            the English training data, built from them by prepare_english_data.py
# Nothing is written to out/, so trained weights are never overwritten.
# If huggingface.co is slow or blocked: export HF_ENDPOINT=https://hf-mirror.com
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
ZH="$(dirname "$ROOT")/zh_archive"
PT="$ROOT/model/pretrained"
FULL=${FULL:-0}; WITH_AUTHOR=${WITH_AUTHOR:-0}
command -v hf >/dev/null || { echo "the 'hf' command is missing: pip install -U huggingface_hub"; exit 1; }
dl() { hf download "$@" ; }

# ---------------- frozen encoders ----------------
dl jingyaogong/siglip2-base-p32-256-ve --local-dir "$PT/siglip2-base-p32-256-ve"
dl jingyaogong/SenseVoiceSmall --local-dir "$PT/SenseVoiceSmall"
dl jingyaogong/mimi --local-dir "$PT/mimi"
dl jingyaogong/campplus --local-dir "$PT/campplus"

# ---------------- llm (text): originals ----------------
dl jingyaogong/minimind_dataset sft_t2t_mini.jsonl rlaif.jsonl dpo.jsonl \
   agent_rl.jsonl agent_rl_math.jsonl lora_exam.jsonl lora_identity.jsonl lora_medical.jsonl --repo-type dataset --local-dir "$ZH/llm/dataset"
[ "$FULL" = 1 ] && dl jingyaogong/minimind_dataset pretrain_t2t.jsonl sft_t2t.jsonl --repo-type dataset --local-dir "$ZH/llm/dataset"

# ---------------- vision: originals ----------------
dl jingyaogong/minimind-v_dataset sft_i2t.parquet pretrain_i2t.parquet --repo-type dataset --local-dir "$ZH/vision/dataset"

# ---------------- omni: the speech data is already English, so it goes straight into the project ----------------
dl jingyaogong/minimind-o_dataset sft_t2a_mini.parquet sft_a2a_mini.parquet --repo-type dataset --local-dir "$ROOT/dataset/omni"
[ "$FULL" = 1 ] && dl jingyaogong/minimind-o_dataset sft_t2a.parquet sft_a2a.parquet --repo-type dataset --local-dir "$ROOT/dataset/omni"

if [ "$WITH_AUTHOR" = 1 ]; then
  dl jingyaogong/minimind-3-pytorch --include "*.pth" --local-dir "$ZH/llm/out"
  dl jingyaogong/minimind-3v-pytorch --include "*.pth" --local-dir "$ZH/vision/out"
  dl jingyaogong/minimind-3o-pytorch --include "*.pth" --local-dir "$ZH/omni/out"
fi
echo "ALL DOWNLOADS DONE"

# ---------------- English training data ----------------
PY="${PYTHON:-$( [ -x "$ROOT/.venv-deumodels/bin/python" ] && echo "$ROOT/.venv-deumodels/bin/python" || echo python3 )}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$ROOT/.hf_datasets_cache}"
"$PY" -u "$ROOT/prepare_english_data.py"
echo "ENGLISH DATA DONE (including the held-out *_val files)"
