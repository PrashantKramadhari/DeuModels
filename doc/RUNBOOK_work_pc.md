# Runbook: DeuModels on the work PC

Every command runs from the project folder (`DeuModels/`), and all of them were tested on an RTX 3080 10 GB. Each
step says what success looks like. If a step fails, stop and keep its log file: every stage writes to `logs/`.

## 0. What the work PC needs

- An NVIDIA GPU with at least 10 GB of memory and a working driver. Check with `nvidia-smi`: it should print the GPU
  name and a CUDA version of 12.4 or higher.
- Linux, or Windows with WSL2 (the scripts are bash).
- About 70 GB of free disk:
  - 20 GB for the project
  - 6 GB for the Python environment
  - up to 30 GB for the datasets cache, which is built on first use
  - room for new weights
- Internet access once, for step 2 (Python packages only: the data and models are in the copy). The lm-eval
  benchmarks (step 4) also download their test sets once.

## 1. Copy the project

On THIS PC:

```bash
bash transfer/make_transfer.sh /media/<usb-drive>/DeuModels      # a folder, or ...
bash transfer/make_transfer.sh /media/<usb-drive>/DeuModels.tar  # ... one .tar file
```

The copy (about 20 GB) holds:
- code, launchers and docs
- every English dataset
- all trained weights in `out/`
- the frozen encoders in `model/pretrained/` and the reward model `internlm2-1_8b-reward/`
- the TensorBoard history

It leaves out caches, resume states and the `eval_out/*/hf/` model copies, all of which can be rebuilt.

On the work PC, put it on a local Linux disk and unpack it there (`tar -xf DeuModels.tar`). Keep it off a Windows
or NTFS drive if you can, because those are slower and lose the execute permission. Then:

```bash
cd DeuModels
chmod +x launch_*.sh download_all.sh transfer/*.sh      # only needed if the copy lost the execute permission
```

## 2. Install the Python environment (about 10 minutes)

```bash
bash transfer/setup_uv.sh
```

This installs `uv` if it is missing, then makes `.venv-deumodels/` with:
- Python 3.11
- torch 2.6.0 with CUDA 12.4
- transformers 4.57.6
- datasets 3.6.0
- tensorboard and lm-eval

The versions are pinned in `transfer/constraints.txt`.

**Success:** the last lines print `CUDA available: True` and the GPU name. If they print `False`, fix the NVIDIA
driver before going on.

The launchers use `.venv-deumodels` automatically. For any other command, run `source .venv-deumodels/bin/activate`
first.

## 3. Check that everything is in place (1 minute)

```bash
./launch_llm.sh list
./launch_vision.sh list
./launch_omni.sh list
ls out/llm out/vision out/omni
```

**Success:** the three lists print, and `out/` shows:
- `out/llm`: `pretrain_768.pth`, `full_sft_768.pth`, `dpo_768.pth`, `lora_medical_768.pth`, `toolsft_768.pth`,
  `dllm_768.pth`
- `out/vision`: `pretrain_vlm_768.pth`, `sft_vlm_768.pth`
- `out/omni`: `sft_t2a_768.pth`, `sft_a2a_proj_768.pth`, `sft_omni_768.pth`

A quick model test, which answers a few fixed questions:

```bash
./launch_llm.sh chat --weight full_sft      # choose [0] for the automatic test, Ctrl+C to quit
```

## 4. Check the trained models (optional, about 1 hour)

These numbers were measured on this PC. Your results should match to within about 0.01 (validation) or 1 point
(benchmarks).

```bash
./launch_llm.sh val --weight full_sft --data sft      # validation loss ~1.666
./launch_llm.sh bench --weight full_sft               # arc_easy ~36.9, piqa ~57.0, ... (about 15 min)
./launch_llm.sh toolcall-test                         # held-out ~275/300 exact
./launch_vision.sh eval                               # English descriptions of dataset/vision/eval_images
./launch_omni.sh eval --mode 0                        # spoken answers as mp3 in eval_out/omni/output_audio/
```

## 5. Train

Every stage is one command. The launcher picks batch sizes for the GPU (below), and extra flags override them.
Worked examples for everyday tasks are in [EXAMPLES.md](EXAMPLES.md). **A stage overwrites a
weight file of the same name.** To keep the delivered weights, add `--save_weight <new_name>` and point the next
stage at it with `--from_weight <new_name>`.

Run long stages so they survive closing the terminal, and so the output is kept:

```bash
nohup ./launch_llm.sh moe-pretrain > logs/moe_pretrain.log 2>&1 &
tail -f logs/moe_pretrain.log                     # Ctrl+C stops only the viewing, not the training
```

Watch the training curves in a second terminal:

```bash
.venv-deumodels/bin/tensorboard --logdir logs/tensorboard     # open http://localhost:6006
```

### Batch sizes and GPU memory

Each launcher checks the GPU when it starts and prints `profile full` or `profile small`:

- **full** (20 GB or more, so your 48 GB card): the trainers' own batch sizes. These are the original author's
  settings for a 24 GB card, and the cloud run scaled up from them. The omni stages use the author's 40/40/16.
- **small** (under 20 GB): smaller batches with more gradient accumulation, measured on the RTX 3080 10 GB here.
  The full settings run out of memory there for MoE, RL, dllm and omni.

`DEU_GPU=small ./launch_llm.sh ...` or `DEU_GPU=full ...` forces a profile. On 48 GB you can also go bigger than
"full" to train faster, for example `./launch_llm.sh moe-pretrain --batch_size 64 --accumulation_steps 4`. Keep
batch_size x accumulation_steps the same (256 for pretrain), so the learning rate still fits.

Peak memory measured here with the small profile, so on 48 GB every stage has plenty of room:

| Stage | Peak (10 GB card, small profile) |
|---|---|
| pretrain / sft / dpo / lora | 7.2 / 7.7 / 6.1 / 5.0 GB |
| dllm | 6.8 GB |
| vision pretrain / sft | 4.0 / 2.9 GB |
| omni t2a / a2a-proj / a2a | 7.2 / 5.9 / 6.4 GB |
| moe-pretrain / moe-sft / distill | 7.5 / 7.9 / 7.9 GB |
| agent-rl / grpo / ppo (with the 1.8B reward model loaded) | 7.9 / 8.7 / 7.9 GB |
| vision moe-pretrain | 5.2 GB |
| omni moe-t2a (315M MoE omni model, batch 4) | 9.8 GB: nearly full, batch 8 runs out of memory |

### The stages still to do, all at once

```bash
nohup ./train_all.sh > logs/train_all.log 2>&1 &     # moe-pretrain -> moe-sft -> distill -> agent-rl -> MoE vision and omni -> the kd stages
tail -f logs/train_all.log                           # START / DONE per stage; each stage's output: logs/train_llm_<stage>.log
```

- It stops at the first failure and prints the end of that stage's log.
- If it stops or the PC restarts, run the same command again. Finished stages are skipped, and the interrupted one
  continues from its last resume state.
- Other stages: `STAGES="llm:agent-rl" nohup ./train_all.sh ...`. The comments at the top of `train_all.sh` list
  every option.

The same stages one by one, if you'd rather watch each:


1. **MoE model** (198M parameters, 4 experts). It has a `_moe` suffix in its file names, so it does not overwrite
   the dense model.
   ```bash
   nohup ./launch_llm.sh moe-pretrain > logs/moe_pretrain.log 2>&1 &   # -> out/llm/pretrain_768_moe.pth
   nohup ./launch_llm.sh moe-sft      > logs/moe_sft.log 2>&1 &        # -> out/llm/full_sft_768_moe.pth
   ./launch_llm.sh val --weight full_sft --use_moe 1 --data sft          # compare with the dense 1.666
   ./launch_llm.sh bench --weight full_sft --use_moe 1
   ```
2. **Distillation** (optional, only after `moe-sft`): the MoE model teaches the dense one.
   `nohup ./launch_llm.sh distill > logs/distill.log 2>&1 &` writes `out/llm/full_dist_768.pth`.
3. **Agentic RL for tool use.** It starts from `toolsft` and uses the reward model `internlm2-1_8b-reward/`, writing
   `out/llm/agent_768.pth`.
   ```bash
   nohup ./launch_llm.sh agent-rl > logs/agent_rl.log 2>&1 &
   ./launch_llm.sh toolcall-test --weight_path out/llm/agent_768.pth   # compare with toolsft
   ```
   It is slow, because each question is answered several times. In the log, the reward should rise over the first
   few hundred steps.
4. **GRPO / PPO** (optional): `./launch_llm.sh grpo` and `./launch_llm.sh ppo` write `out/llm/grpo_768.pth` and
   `out/llm/ppo_actor_768.pth`.

### Optional: KL-direction experiments (distillation, self-distillation, MOPD)

These are part of the default `./train_all.sh` run. To run only them:

```bash
STAGES=kd nohup ./train_all.sh > logs/train_all.log 2>&1 &
```

The group runs `mopd`, `mopd-reverse`, `self-distill`, `self-distill-reverse` and `distill-reverse` (forward distillation is
`llm:distill`). "Reverse" means `--kl reverse`: KL(student || teacher) instead of KL(teacher || student).

- **Weights needed** in `out/llm/`: `full_sft_768.pth`, `toolsft_768.pth`, `lora_medical_768.pth`;
  `distill-reverse` also needs `full_sft_768_moe.pth`.
- **Data needed:** `sft_en.jsonl`, `toolsft_mix_en.jsonl`, `lora_medical_en.jsonl` in `dataset/llm/`.
- **Time on an RTX 3080 10 GB:** about 5 h per MOPD stage and about 8 h per distillation stage (6 epochs).
  `ARGS="--epochs 1"` shortens the distillation stages.
- MOPD keeps batch 4 on any GPU; raise it with `--batch_size` on a larger card. It cannot resume: an interrupted
  MOPD stage starts again.

### Optional: vision and omni on the MoE model

Once `llm:moe-sft` has finished (`out/llm/full_sft_768_moe.pth` exists), the vision and omni models can be trained
on it as well. Their files get a `_moe` suffix, so the delivered vision and omni weights stay as they are.

```bash
DRY=1 STAGES=moe-all ./train_all.sh                               # the plan: 2 vision + 3 omni stages
STAGES=moe-all nohup ./train_all.sh > logs/train_all.log 2>&1 &   # run them (or STAGES=vision-moe / omni-moe)
./launch_vision.sh moe-eval                                       # afterwards: describe the test images
./launch_omni.sh moe-eval --mode 0                                # spoken answers in eval_out/omni/output_audio
```

Results: `out/vision/pretrain_vlm_768_moe.pth`, `sft_vlm_768_moe.pth`, `out/omni/sft_t2a_768_moe.pth`,
`sft_a2a_proj_768_moe.pth`, `sft_omni_768_moe.pth`.

### Re-training a stage that is already done

You only need this to reproduce the delivered results:

| What | Command | Result |
|---|---|---|
| text pretrain | `./launch_llm.sh pretrain` | `out/llm/pretrain_768.pth`, about 2 h per epoch |
| chat SFT | `./launch_llm.sh sft` | `full_sft` |
| DPO | `./launch_llm.sh dpo` | `dpo` (saved in fp32: see RUN_GUIDE.md) |
| medical LoRA | `./launch_llm.sh lora` | `lora_medical` |
| tool-calling SFT | `./launch_llm.sh tool-sft` | `toolsft`, about 20 min |
| diffusion LM | `./launch_llm.sh dllm` | `dllm` |
| vision | `./launch_vision.sh pretrain`, then `./launch_vision.sh sft` | `pretrain_vlm`, `sft_vlm` |
| omni | `./launch_omni.sh t2a`, then `a2a-proj`, then `a2a` | `sft_t2a`, `sft_a2a_proj`, `sft_omni` |

The first run of a dataset builds its Arrow cache in `.hf_datasets_cache/`. That takes a few minutes, and up to
30 minutes and about 20 GB for the vision SFT file. Later runs start at once.

### If a run stops

- Run the same command again with `--from_resume 1`. It continues from the last resume state in
  `checkpoints/llm/` (saved every `--save_interval` steps).
- If it ran out of memory (`CUDA out of memory`), halve `--batch_size` and double `--accumulation_steps`. This keeps
  the same effective batch size.

## 6. Bring results back

Copy `out/<mode>/` (new `.pth` files), `logs/tensorboard/`, and `eval_out/` back to this PC.
