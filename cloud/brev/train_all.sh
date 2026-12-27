#!/usr/bin/env bash
# The whole English DeuModels pipeline, one stage after another, ON THE BREV MACHINE.
#
#   cd ~/DeuModels && nohup bash cloud/brev/train_all.sh > logs/train_all.log 2>&1 &      (start; survives logging out)
#   tail -f logs/train_all.log                                                      (which stage is running)
#   tail -f logs/cloud_<stage>.log                                                  (that stage's own output)
#
# Stages (in order; each one loads the weights the one before it saved):
#   pretrain      text model from scratch on pretrain_en          -> out/llm/pretrain_768.pth
#   sft           chat fine-tuning on sft_en                      -> out/llm/full_sft_768.pth
#   dpo           preference tuning on dpo_en                     -> out/llm/dpo_768.pth
#   lora          medical LoRA adapter on lora_medical_en         -> out/llm/lora_medical_768.pth
#   vlm_pretrain  vision projector, starts from out/llm/full_sft  -> out/vision/pretrain_vlm_768.pth
#   vlm_sft       vision chat fine-tuning                         -> out/vision/sft_vlm_768.pth
#   dllm          OPTIONAL, not in the default list: diffusion LM from full_sft (fills in masked tokens instead of
#                 writing left to right), DLLM_EPOCHS (default 2) -> out/llm/dllm_768.pth
#                 run it with e.g.  STAGES="dllm" bash cloud/brev/train_all.sh
#   omni          3-step speech recipe (text->speech, speech->speech projector, speech->speech full)
#                 starts from out/llm/full_sft                    -> out/omni/sft_omni_768.pth
#
# Settings (environment variables), e.g.  STAGES="sft dpo" PRE_BS=128 bash cloud/brev/train_all.sh
#   STAGES     which stages to run (default: all of the above)
#   NGPU       GPUs to use (default: all). >1 runs each stage with torchrun (data-parallel, same code)
#   *_BS       per-GPU batch sizes, sized for one 80 GB GPU (H100/A100-80G); halve them on a 40 GB GPU
#   COMPILE=1  torch.compile (~10-30% faster after a slow first minute)
#   SMOKE=1    test run: every stage for only SMOKE_SECS seconds (default 180), saving every 20 steps so the next stage
#              has weights to load. Finds missing files / out-of-memory / bad flags in ~25 min (~$1) instead of hours
#              into the real run. Afterwards it deletes everything it wrote (weights, resume states, logs), so the
#              real run starts clean. ALWAYS do this once on a new machine:  SMOKE=1 bash cloud/brev/train_all.sh
#
# Batch sizes vs. your PC: pretraining keeps the same 256 rows per weight update (32 x 8 accumulation on the 3080 =
# 256 x 1 here), so its learning rate is still right. The other stages use 4x the PC batch, the way the original
# author scales with more GPUs; if a stage's loss looks worse than expected, set its batch size back.
#
# Interrupted? Run the same command again: a stage whose resume file exists in checkpoints/ continues from its last
# save (every 1,000 steps); finished stages end almost at once. To redo a stage from scratch, delete its
# checkpoints/<mode>/<name>_768_resume.pth first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate deumodels
export HF_DATASETS_CACHE="$ROOT/.hf_datasets_cache"
mkdir -p "$ROOT/logs"
cd "$ROOT"

STAGES=${STAGES:-"pretrain sft dpo lora vlm_pretrain vlm_sft omni"}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
NW=${NW:-$(( $(nproc) / NGPU < 16 ? $(nproc) / NGPU : 16 ))}   # data-loader workers per GPU
PRE_BS=${PRE_BS:-256}; SFT_BS=${SFT_BS:-64}; DPO_BS=${DPO_BS:-16}; LORA_BS=${LORA_BS:-128}
VLMP_BS=${VLMP_BS:-64}; VLMS_BS=${VLMS_BS:-16}; OMNI_BS=${OMNI_BS:-40}; OMNI3_BS=${OMNI3_BS:-16}
COMPILE=${COMPILE:-0}
SMOKE=${SMOKE:-0}; SMOKE_SECS=${SMOKE_SECS:-180}
SMOKE_ARGS=(); [ "$SMOKE" = 1 ] && SMOKE_ARGS=(--log_interval 5 --save_interval 20 --eval_interval 20 --eval_batches 2 --tb_dir "$ROOT/logs/smoke_tb")
echo "[$(date '+%F %T')] stages: $STAGES | GPUs: $NGPU | workers/GPU: $NW"

# run <mode> <stage-name> <resume-name> <script under trainer/<mode>/> [args...]
# The resume name is what the trainer saves as checkpoints/<mode>/<name>_768_resume.pth. --from_resume 1 is passed
# only if that file exists: omni treats --from_resume 1 as "do not copy the LLM weights into the talker", which would
# be wrong on a fresh start.
run() {
  local mode=$1 name=$2 ckpt=$3 script="trainer/$1/$4"; shift 4
  local log="$ROOT/logs/cloud_${name}.log" resume=0 launcher=(python)
  [ -f "$ROOT/checkpoints/$mode/${ckpt}_768_resume.pth" ] && resume=1
  [ "$NGPU" -gt 1 ] && launcher=(torchrun --standalone --nproc_per_node "$NGPU")
  local compile=(); [ "$COMPILE" = 1 ] && [ "$mode" = llm ] && compile=(--use_compile 1)
  echo "[$(date '+%F %T')] START $name (resume=$resume)  log: logs/cloud_${name}.log"
  if [ "$SMOKE" = 1 ]; then
    # stopped by timeout (exit 124) on purpose: it passes if training steps ran and a weight file was saved
    local rc=0 marker; marker=$(mktemp)   # weight files newer than this were written by this stage
    local smoke=("${SMOKE_ARGS[@]}")
    # trainers without validation (dllm, RL) do not know the eval flags: keep only the logging/saving ones
    grep -q -- '--eval_interval' "$script" || smoke=(--log_interval 5 --save_interval 20 --tb_dir "$ROOT/logs/smoke_tb")
    timeout "$SMOKE_SECS" "${launcher[@]}" "$script" --num_workers "$NW" --from_resume 0 "${compile[@]}" "$@" "${smoke[@]}" > "$log" 2>&1 || rc=$?
    if { [ $rc = 0 ] || [ $rc = 124 ]; } && grep -q "Epoch:\[" "$log" && find "$ROOT/out/$mode" -name '*.pth' -newer "$marker" | grep -q .; then
      echo "[$(date '+%F %T')] SMOKE OK $name: $(grep "Epoch:\[" "$log" | tail -1 | cut -c1-110)"
      grep "validation:" "$log" | tail -1 || true
    else
      echo "[$(date '+%F %T')] SMOKE FAILED $name (exit $rc). Last lines of its log:"; tail -25 "$log"; exit 1
    fi
    return
  fi
  if ! "${launcher[@]}" "$script" --num_workers "$NW" --from_resume "$resume" "${compile[@]}" "$@" > "$log" 2>&1; then
    echo "[$(date '+%F %T')] FAILED $name. Last lines of its log:"; tail -25 "$log"; exit 1
  fi
  echo "[$(date '+%F %T')] DONE  $name"
}

# after a smoke test: remove every file it made, so the real run neither loads its weights nor "resumes" it
smoke_cleanup() {
  for m in llm vision omni; do
    rm -f "$ROOT/out/$m"/*.pth "$ROOT/checkpoints/$m"/*_resume.pth
  done
  rm -rf "$ROOT/logs/smoke_tb"
}
if [ "$SMOKE" = 1 ]; then
  # the cleanup deletes all weights, so never smoke-test on top of real results
  if find "$ROOT/out" "$ROOT/checkpoints" -name '*.pth' 2>/dev/null | grep -q .; then
    echo "SMOKE=1 refused: weights or resume states already exist in out/ or checkpoints/ (a smoke test deletes them)."
    echo "Move them away first, or skip the smoke test."; exit 1
  fi
  trap smoke_cleanup EXIT
fi

for s in $STAGES; do
  case $s in
    pretrain) run llm pretrain pretrain train_pretrain.py --batch_size "$PRE_BS" --accumulation_steps 1 ;;
    sft)      run llm sft full_sft train_full_sft.py --batch_size "$SFT_BS" ;;
    dpo)      run llm dpo dpo train_dpo.py --batch_size "$DPO_BS" ;;
    lora)     run llm lora lora_medical train_lora.py --batch_size "$LORA_BS" ;;
    dllm)     run llm dllm dllm train_dllm.py --batch_size "${DLLM_BS:-64}" --epochs "${DLLM_EPOCHS:-2}" ;;
    # the vision and omni models start from the chat model out/llm/full_sft_768.pth (--from_dir out/llm)
    vlm_pretrain) run vision vlm_pretrain pretrain_vlm train_pretrain_vlm.py --from_weight full_sft --from_dir out/llm --batch_size "$VLMP_BS" ;;
    vlm_sft)  run vision vlm_sft sft_vlm train_sft_vlm.py --from_weight pretrain_vlm --from_dir out/vision --batch_size "$VLMS_BS" ;;
    omni)
      run omni omni_1_t2a sft_t2a train_sft_omni.py --data_path dataset/omni/sft_t2a_mini.parquet --epochs 1 \
          --learning_rate 5e-4 --batch_size "$OMNI_BS" --max_seq_len 512 --from_weight full_sft --from_dir out/llm --save_weight sft_t2a
      run omni omni_2_a2a_proj sft_a2a_proj train_sft_omni.py --data_path dataset/omni/sft_a2a_mini.parquet --epochs 1 \
          --learning_rate 5e-4 --batch_size "$OMNI_BS" --max_seq_len 640 --mode audio_proj --from_weight sft_t2a --from_dir out/omni --save_weight sft_a2a_proj
      run omni omni_3_a2a sft_omni train_sft_omni.py --data_path dataset/omni/sft_a2a_mini.parquet --epochs 1 \
          --learning_rate 2e-5 --batch_size "$OMNI3_BS" --max_seq_len 768 --from_weight sft_a2a_proj --from_dir out/omni --save_weight sft_omni ;;
    *) echo "unknown stage: $s"; exit 1 ;;
  esac
done
if [ "$SMOKE" = 1 ]; then
  echo "[$(date '+%F %T')] SMOKE TEST PASSED for all stages (its files are being deleted). Start the real run:"
  echo "    nohup bash cloud/brev/train_all.sh > logs/train_all.log 2>&1 &"
else
  echo "[$(date '+%F %T')] ALL DONE. On your PC: cloud/brev/pull.sh <ssh-host>, then STOP the instance (brev stop <name>)"
fi
