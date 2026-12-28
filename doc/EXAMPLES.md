# DeuModels by example

Copy-paste recipes for the things you do most. Run every command from the project folder (`DeuModels/`).
For every stage and flag, see [COMMANDS.md](COMMANDS.md); to set up a new PC, see [RUNBOOK_work_pc.md](RUNBOOK_work_pc.md).

Contents:
1. [See what there is](#1-see-what-there-is)
2. [Run one stage](#2-run-one-stage)
3. [Run several stages unattended](#3-run-several-stages-unattended)
4. [Watch a run](#4-watch-a-run)
5. [Stop, resume, redo](#5-stop-resume-redo)
6. [Try something without overwriting a delivered model](#6-try-something-without-overwriting-a-delivered-model)
7. [Batch size and GPU memory](#7-batch-size-and-gpu-memory)
8. [The MoE family: text, vision and omni](#8-the-moe-family-text-vision-and-omni)
9. [Check and compare models](#9-check-and-compare-models)
10. [Talk to a model](#10-talk-to-a-model)
11. [Bring results back from another PC](#11-bring-results-back-from-another-pc)
12. [Debug and learn: step through the code in VS Code](#12-debug-and-learn-step-through-the-code-in-vs-code)

---

## 1. See what there is

```bash
./launch_llm.sh list        # every text-model stage, and the GPU profile it will use
./launch_vision.sh list
./launch_omni.sh list
ls out/llm out/vision out/omni   # the weights you have
```

The second line of every `list` says which settings the launcher picked:

```
GPU: 49140 MB -> profile full (DEU_GPU=small|full to change it)
```

`full` means the original recipe (any GPU with 20 GB or more), `small` means smaller batches for a 10 GB card.

## 2. Run one stage

```bash
./launch_llm.sh sft                                   # in the terminal; closing it stops the run
nohup ./launch_llm.sh sft > logs/sft.log 2>&1 &       # in the background; survives closing the terminal
```

Extra flags go after the stage name and win over the stage's own settings:

```bash
./launch_llm.sh sft --epochs 1 --learning_rate 5e-6
./launch_vision.sh eval --image_dir ~/Pictures/test
```

Every stage prints where it reads from and writes to. For example `./launch_llm.sh sft` reads
`out/llm/pretrain_768.pth` and writes `out/llm/full_sft_768.pth`.

## 3. Run several stages unattended

`train_all.sh` runs stages one after another, skips the ones already finished and continues an interrupted one.

```bash
DRY=1 ./train_all.sh                                   # show the plan, start nothing
nohup ./train_all.sh > logs/train_all.log 2>&1 &       # default: llm moe-pretrain, moe-sft, distill, agent-rl, then moe-all and kd
```

Choose the stages with `STAGES`, as `mode:stage` (the names from `list`):

```bash
STAGES="llm:agent-rl" nohup ./train_all.sh > logs/train_all.log 2>&1 &
STAGES="llm:moe-sft vision:moe-pretrain vision:moe-sft" nohup ./train_all.sh > logs/train_all.log 2>&1 &
```

Or a named group:

| `STAGES=` | Runs |
|---|---|
| *(not set)* | `llm:moe-pretrain llm:moe-sft llm:distill llm:agent-rl`, then `moe-all`, then `kd` |
| `kd` | `llm:mopd llm:mopd-reverse llm:self-distill llm:self-distill-reverse llm:distill-reverse` |
| `vision-moe` | `vision:moe-pretrain vision:moe-sft` |
| `omni-moe` | `omni:moe-t2a omni:moe-a2a-proj omni:moe-a2a` |
| `moe-all` | both of the above |
| `llm`, `vision`, `omni`, `everything` | the whole dense recipe from scratch: **replaces the delivered weights** |

Flags for every stage of the run go in `ARGS`:

```bash
ARGS="--epochs 1" STAGES=vision-moe DRY=1 ./train_all.sh     # check first
ARGS="--epochs 1" STAGES=vision-moe nohup ./train_all.sh > logs/train_all.log 2>&1 &
```

## 4. Watch a run

```bash
tail -f logs/train_all.log                   # which stage runs: START / DONE / FAILED lines
tail -f logs/train_llm_moe-pretrain.log      # that stage's own output (train_<mode>_<stage>.log)
nvidia-smi                                   # GPU memory and load
.venv-deumodels/bin/tensorboard --logdir logs/tensorboard    # curves, http://localhost:6006
```

`Ctrl+C` in `tail -f` stops only the viewing. A training line looks like this:

```
Epoch:[1/2](1200/48000), loss: 3.1416, ..., lr: 0.00049, epoch_time: 210.0min
```

`(1200/48000)` is step / steps in this epoch, and `epoch_time` is the minutes left in this epoch. It settles after a
few hundred steps.

## 5. Stop, resume, redo

```bash
pkill -f train_all.sh; pkill -f trainer/          # stop a train_all.sh run and its stage
nohup ./train_all.sh > logs/train_all.log 2>&1 &  # same command again: continues where it stopped
```

A single stage started by hand continues with `--from_resume 1`:

```bash
nohup ./launch_llm.sh moe-pretrain --from_resume 1 > logs/moe_pretrain.log 2>&1 &
```

Resume states are written every `--save_interval` steps (default 1000) to `checkpoints/<mode>/`, so at most that
much work is lost.

To run a stage again that `train_all.sh` already finished, delete its marker:

```bash
ls logs/done/                       # one file per finished stage, e.g. llm_moe-sft
rm logs/done/llm_moe-sft
```

## 6. Try something without overwriting a delivered model

**A stage overwrites a weight file of the same name.** Give your try its own name with `--save_weight`, and point
the next stage at it with `--from_weight`:

```bash
./launch_llm.sh sft --epochs 1 --save_weight sft_try           # -> out/llm/sft_try_768.pth
./launch_llm.sh val --weight sft_try --data sft                 # compare with full_sft
./launch_llm.sh dpo --from_weight sft_try --save_weight dpo_try
```

Vision and omni read the text model from `out/llm/` (`--from_dir out/llm`), so they can start from any text model:

```bash
./launch_vision.sh pretrain --from_weight dpo --save_weight vlm_from_dpo
```

## 7. Batch size and GPU memory

```bash
DEU_GPU=small ./launch_llm.sh moe-sft         # force the 10 GB settings, e.g. while another job uses the GPU
DEU_GPU=full  ./launch_llm.sh moe-sft         # force the original recipe
```

To use more of a big card, raise `--batch_size` and lower `--accumulation_steps` by the same factor, so each weight
update still sees the same number of samples:

```bash
./launch_llm.sh moe-pretrain --batch_size 64 --accumulation_steps 4     # 64 x 4 = 256, like 32 x 8
```

On `CUDA out of memory`, do the reverse: halve `--batch_size` and double `--accumulation_steps`, then resume.
For the RL stages, fewer answers per question saves the most memory: `--num_generations 2`.

## 8. The MoE family: text, vision and omni

The MoE text model (198M parameters, 4 experts, about 65M active per token) has its own vision and omni versions. Every
MoE file has a `_moe` suffix, so the dense models are never touched.

```
llm:     moe-pretrain -> moe-sft  =  out/llm/full_sft_768_moe.pth
vision:  full_sft_768_moe -> moe-pretrain -> moe-sft                    = out/vision/sft_vlm_768_moe.pth
omni:    full_sft_768_moe -> moe-t2a -> moe-a2a-proj -> moe-a2a          = out/omni/sft_omni_768_moe.pth
```

All at once, after the text model's MoE stages:

```bash
STAGES="llm:moe-pretrain llm:moe-sft" nohup ./train_all.sh > logs/train_all.log 2>&1 &   # if not done yet
STAGES=moe-all nohup ./train_all.sh > logs/train_all.log 2>&1 &                          # vision + omni MoE
```

Or one by one:

```bash
./launch_vision.sh moe-pretrain      # -> out/vision/pretrain_vlm_768_moe.pth
./launch_vision.sh moe-sft           # -> out/vision/sft_vlm_768_moe.pth
./launch_vision.sh moe-eval          # describe the test images

./launch_omni.sh moe-t2a             # -> out/omni/sft_t2a_768_moe.pth
./launch_omni.sh moe-a2a-proj        # -> out/omni/sft_a2a_proj_768_moe.pth
./launch_omni.sh moe-a2a             # -> out/omni/sft_omni_768_moe.pth
./launch_omni.sh moe-eval --mode 0   # text questions, spoken answers in eval_out/omni/output_audio
```

The MoE text model is checked like the dense one, with `--use_moe 1`:

```bash
./launch_llm.sh val   --weight full_sft --use_moe 1 --data sft
./launch_llm.sh bench --weight full_sft --use_moe 1 --limit 500
./launch_llm.sh chat  --weight full_sft --use_moe 1
```

## 9. Check and compare models

```bash
./launch_llm.sh val --weight full_sft --data sft       # validation loss: lower is better
./launch_llm.sh val --weight dpo --data sft
./launch_llm.sh bench --weight full_sft --limit 500    # 5 benchmarks, 500 questions each
./launch_llm.sh bench --weight full_sft                # all questions (~15 min)
./launch_llm.sh toolcall-test                          # tool calling of toolsft
./launch_llm.sh toolcall-test --weight_path out/llm/agent_768.pth    # the same for agent RL
```

Every run adds one line to a results file, so earlier runs stay for comparison:

```bash
tail -3 eval_out/llm/val_results.jsonl
tail -3 eval_out/llm/bench_results.jsonl
```

Reference values of the delivered models (validation loss): pretrain 2.944 (`--data pretrain`), full_sft 1.666
(`--data sft`). A benchmark difference smaller than about twice its stderr is noise.

## 10. Talk to a model

```bash
./launch_llm.sh chat --weight full_sft                            # [0] fixed test questions, [1] your own
./launch_llm.sh chat --weight full_sft --lora_weight lora_medical
python scripts/llm/serve_openai_api.py --weight full_sft          # OpenAI-compatible API on port 8998
./launch_vision.sh eval --image_dir ~/Pictures/test               # describe your own images
./launch_omni.sh eval --mode 2                                    # answer the spoken test questions with speech
```

## 11. Bring results back from another PC

Only new files are needed. From the other PC, copy:

```
out/llm/*.pth, out/vision/*.pth, out/omni/*.pth   the new weights (e.g. *_moe.pth, full_dist_768.pth, agent_768.pth)
logs/tensorboard/                                 training curves
logs/train_*.log                                  the stage logs
eval_out/                                         evaluation results (leave out eval_out/*/hf: it can be rebuilt)
```

Put them in the same folders here. Nothing else needs to change: every command finds them by name.

## 12. Debug and learn: step through the code in VS Code

VS Code's **Run and Debug** panel lists every stage (from `.vscode/launch.json`). The entries are set up for
learning, not for real training:

| Entry | What it does differently from the launcher |
|---|---|
| training stages, e.g. `LLM · sft (debug: ...)` | trains on 64 rows from `dataset/<mode>/debug/`, batch size 2, one epoch, a log line every step, a save every 10 steps, validation on 16 rows every 10 steps, data loading in the main process |
| `LLM · bench`, `val`, `toolcall-test` | 20 questions / 20 samples / 5 held-out questions |
| `chat`, `VISION · eval`, `OMNI · eval` | answers cut at 64 tokens |

**Debugging never touches your real weights.** Every training entry still *starts* from the real weights in
`out/<mode>/`, but it *saves* to `debug_out/<mode>/debug_<stage>_768.pth` (resume state:
`checkpoints/<mode>/debug_*`). The evaluation entries write their results (bench and val lines, tool-call
answers, omni mp3s) to `debug_out/<mode>/` as well, so `eval_out/` keeps only real results.
Delete `debug_out/` and `checkpoints/*/debug_*` whenever you like: the resume states hold the optimizer too
(about 1 GB per stage, 14 GB after running every entry once).

Everything works from VS Code alone, with no terminal step:

- **Open the `DeuModels` folder** in VS Code (File → Open Folder), with the Python extension installed. The project
  settings (`.vscode/settings.json`) select `.venv-deumodels` as the interpreter, and every entry names it too.
- **The tiny data makes itself.** Before a training entry starts, the task *DeuModels: make debug data* writes
  any missing file of `dataset/<mode>/debug/` (64 rows from the start of each real file, about 3 MB in all).
  The first time takes a few seconds; afterwards it is instant. To rebuild it, delete `dataset/*/debug/`.
- **The list is grouped** by LLM, VISION and OMNI, in training order.

For example, to see how one SFT step works:

1. Open `trainer/llm/train_full_sft.py` and set a breakpoint (click left of the line number) on the line
   `res = model(input_ids, labels=labels)` inside `train_epoch`.
2. Run and Debug → `LLM · sft (debug: ...)` → F5. It stops at the breakpoint after a few seconds.
3. In the Debug Console look at the batch: `input_ids.shape`, `tokenizer.decode(input_ids[0])`,
   `(labels[0] != -100).sum()` (how many tokens are learned in this sample).
4. F11 steps *into* `model(...)`: `model/llm.py` → `model/layers/layers.py`. The comments there give the
   equation of each part (RMSNorm, RoPE, attention, SwiGLU, MoE); compare them with the tensors, e.g.
   `x.shape`, `scores.shape` in `Attention.forward`.
5. F10 steps over a line, Shift+F11 returns to the caller, F5 runs to the next breakpoint.

Good places for a breakpoint:

| To see | Where |
|---|---|
| how a chat sample becomes tokens and labels | `dataset/llm/lm_dataset.py`, `SFTDataset.__getitem__` |
| one attention layer | `model/layers/layers.py`, `Attention.forward` |
| which expert the router picks (MoE stages) | `model/layers/layers.py`, `MOEFeedForward.forward`, after `topk_idx` |
| the DPO loss | `trainer/llm/train_dpo.py`, `dpo_loss` |
| GRPO advantages from rewards | `trainer/llm/train_grpo.py`, after `advantages = ...` |
| how an image enters the model | `model/vision.py`, where image features replace the `<|image_pad|>` tokens |

Notes:

- The debug entries use the full-size settings otherwise; on a 10 GB card the RL and MoE omni entries may be
  tight. The `moe-*` vision and omni entries need `out/llm/full_sft_768_moe.pth` (train `llm` `moe-sft` first).
- The same settings work from the terminal: copy the `args` of an entry in `.vscode/launch.json`, e.g.
  `python trainer/llm/train_full_sft.py --epochs 1 --batch_size 2 ... --save_dir debug_out/llm --save_weight debug_sft`.
- After changing a stage in `tools/make_launchers.py`, run `python tools/make_launchers.py` to rewrite the entries
  (`.vscode/launch.json`, `tasks.json`; your own `settings.json` entries are kept).
- The tiny data can also be made by hand: `python tools/make_debug_data.py` (`--rows 16` for even fewer).
