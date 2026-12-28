#!/usr/bin/env bash
# Run several training stages one after another, unattended, with one command.
#
#   nohup ./train_all.sh > logs/train_all.log 2>&1 &        start (keeps running after you close the terminal)
#   tail -f logs/train_all.log                              which stage is running (Ctrl+C stops only the viewing)
#   tail -f logs/train_<mode>_<stage>.log                   that stage's own output
#
# Default stages: the work still to do.
#   llm:moe-pretrain llm:moe-sft llm:distill llm:agent-rl, then MoE vision and omni (STAGES=moe-all), then the KL-direction
#   experiments (STAGES=kd, below)
# Choose others with STAGES (mode:stage, the same names as ./launch_<mode>.sh list), for example
#   STAGES="llm:agent-rl" nohup ./train_all.sh > logs/train_all.log 2>&1 &
#   STAGES="vision:pretrain vision:sft omni:t2a omni:a2a-proj omni:a2a" nohup ./train_all.sh > logs/train_all.log 2>&1 &
# or a whole mode, from scratch, in order:  STAGES=llm  STAGES=vision  STAGES=omni  STAGES=everything
# MoE vision / omni (after llm:moe-sft; new _moe files, the dense weights stay):  STAGES=vision-moe  STAGES=omni-moe
#   STAGES=moe-all (both)
# KL-direction experiments, MOPD and self-distillation both ways plus reverse-KL distillation:  STAGES=kd
#   (forward-KL distillation is the existing llm:distill stage)
#   Needs out/llm/full_sft_768.pth, toolsft_768.pth, lora_medical_768.pth; distill-reverse (last) also needs the
#   MoE teacher out/llm/full_sft_768_moe.pth (from llm:moe-pretrain + llm:moe-sft). MOPD restarts if interrupted.
# DRY=1 lists the stages it would run (and which are done) without starting anything.
#   (these REPLACE the delivered weights of those stages, e.g. out/llm/full_sft_768.pth, so copy them away first)
#
# - A stage that finished is skipped next time: its marker is logs/done/<mode>_<stage>. Delete it to run it again.
# - A stage that this script started but that did not finish (marker logs/done/<mode>_<stage>.started) continues from
#   its last resume state (checkpoints/<mode>/, written every --save_interval steps) when you start the script again.
#   Resume states from other, earlier runs are ignored, so every stage here starts fresh the first time.
# - The first failure stops the script; the end of that stage's log is printed.
# - Batch sizes come from the launchers' GPU profile (full on 20 GB or more). Extra flags for every stage: ARGS="..."
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p logs/done

LLM_ALL="llm:pretrain llm:sft llm:dpo llm:lora llm:tool-sft llm:agent-rl llm:moe-pretrain llm:moe-sft llm:distill"
VISION_ALL="vision:pretrain vision:sft"
OMNI_ALL="omni:t2a omni:a2a-proj omni:a2a"
VISION_MOE="vision:moe-pretrain vision:moe-sft"
OMNI_MOE="omni:moe-t2a omni:moe-a2a-proj omni:moe-a2a"
KD_ALL="llm:mopd llm:mopd-reverse llm:self-distill llm:self-distill-reverse llm:distill-reverse"
STAGES=${STAGES:-"llm:moe-pretrain llm:moe-sft llm:distill llm:agent-rl $VISION_MOE $OMNI_MOE $KD_ALL"}
case "$STAGES" in
  llm) STAGES=$LLM_ALL ;;
  vision) STAGES=$VISION_ALL ;;
  omni) STAGES=$OMNI_ALL ;;
  vision-moe) STAGES=$VISION_MOE ;;
  omni-moe) STAGES=$OMNI_MOE ;;
  moe-all) STAGES="$VISION_MOE $OMNI_MOE" ;;
  kd) STAGES=$KD_ALL ;;
  everything) STAGES="$LLM_ALL $VISION_ALL $OMNI_ALL" ;;
esac

# the resume state each stage writes (so an interrupted stage continues instead of starting over)
resume_file() {
  case "$1" in
    llm:pretrain) echo checkpoints/llm/pretrain_768_resume.pth ;;
    llm:sft) echo checkpoints/llm/full_sft_768_resume.pth ;;
    llm:moe-pretrain) echo checkpoints/llm/pretrain_768_moe_resume.pth ;;
    llm:moe-sft) echo checkpoints/llm/full_sft_768_moe_resume.pth ;;
    llm:tool-sft) echo checkpoints/llm/toolsft_768_resume.pth ;;
    llm:dpo) echo checkpoints/llm/dpo_768_resume.pth ;;
    llm:lora) echo checkpoints/llm/lora_medical_768_resume.pth ;;
    llm:agent-rl) echo checkpoints/llm/agent_768_resume.pth ;;
    llm:grpo) echo checkpoints/llm/grpo_768_resume.pth ;;
    llm:ppo) echo checkpoints/llm/ppo_actor_768_resume.pth ;;
    llm:distill) echo checkpoints/llm/full_dist_768_resume.pth ;;
    llm:distill-reverse) echo checkpoints/llm/full_dist_reverse_768_resume.pth ;;
    llm:self-distill) echo checkpoints/llm/self_dist_768_resume.pth ;;
    llm:self-distill-reverse) echo checkpoints/llm/self_dist_reverse_768_resume.pth ;;
    llm:dllm) echo checkpoints/llm/dllm_768_resume.pth ;;
    vision:pretrain) echo checkpoints/vision/pretrain_vlm_768_resume.pth ;;
    vision:sft) echo checkpoints/vision/sft_vlm_768_resume.pth ;;
    omni:t2a) echo checkpoints/omni/sft_t2a_768_resume.pth ;;
    omni:a2a-proj) echo checkpoints/omni/sft_a2a_proj_768_resume.pth ;;
    omni:a2a) echo checkpoints/omni/sft_omni_768_resume.pth ;;
    vision:moe-pretrain) echo checkpoints/vision/pretrain_vlm_768_moe_resume.pth ;;
    vision:moe-sft) echo checkpoints/vision/sft_vlm_768_moe_resume.pth ;;
    omni:moe-t2a) echo checkpoints/omni/sft_t2a_768_moe_resume.pth ;;
    omni:moe-a2a-proj) echo checkpoints/omni/sft_a2a_proj_768_moe_resume.pth ;;
    omni:moe-a2a) echo checkpoints/omni/sft_omni_768_moe_resume.pth ;;
    *) echo "" ;;
  esac
}

# check every name before starting anything, so a typo does not fail hours into the run
for s in $STAGES; do
  mode=${s%%:*}; stage=${s#*:}
  if [ "$mode" = "$s" ] || [ ! -f "launch_$mode.sh" ]; then echo "bad stage '$s': use mode:stage, e.g. llm:moe-sft"; exit 2; fi
  if ! bash "launch_$mode.sh" list | grep -qE "^  $stage "; then echo "unknown stage '$stage' for $mode (see ./launch_$mode.sh list)"; exit 2; fi
done
bash launch_llm.sh list | sed -n 2p
if [ "${DRY:-0}" = 1 ]; then   # DRY=1: show the plan and stop
  for s in $STAGES; do
    if [ -f "logs/done/${s/:/_}" ]; then echo "  $s  (done, skipped)"; else echo "  $s"; fi
  done
  exit 0
fi
echo "[$(date '+%F %T')] stages: $STAGES"

for s in $STAGES; do
  mode=${s%%:*}; stage=${s#*:}; tag="${mode}_${stage}"; log="logs/train_${tag}.log"
  if [ -f "logs/done/$tag" ]; then echo "[$(date '+%F %T')] SKIP  $s (finished on $(cat "logs/done/$tag"); delete logs/done/$tag to redo)"; continue; fi
  resume=(); rf=$(resume_file "$s")
  [ -f "logs/done/$tag.started" ] && [ -n "$rf" ] && [ -f "$rf" ] && resume=(--from_resume 1)
  date '+%F %T' > "logs/done/$tag.started"
  echo "[$(date '+%F %T')] START $s ${resume[*]:+(continuing from $rf)}  log: $log"
  # shellcheck disable=SC2086
  if bash "launch_$mode.sh" "$stage" ${resume[@]+"${resume[@]}"} ${ARGS:-} >> "$log" 2>&1; then
    date '+%F %T' > "logs/done/$tag"; rm -f "logs/done/$tag.started"
    echo "[$(date '+%F %T')] DONE  $s"
  else
    echo "[$(date '+%F %T')] FAILED $s. Last lines of $log:"; tail -25 "$log"
    echo "Fix the cause, then start ./train_all.sh again: finished stages are skipped, this one continues."
    exit 1
  fi
done
echo "[$(date '+%F %T')] ALL DONE. New weights are in out/<mode>/; bring them back with logs/tensorboard/."
