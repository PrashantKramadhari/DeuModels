# Run guide: DeuModels (llm · vision · omni)

DeuModels is the English-only version of three small models that share one 64M-parameter language model:

| Mode | What it is | Starts from |
|---|---|---|
| **llm** | text chat model (64M dense, or 198M MoE with 4 experts) | trained from scratch |
| **vision** | image + text in, text out (frozen SigLIP2 image encoder + a projector) | `out/llm/full_sft_768.pth` |
| **omni** | text, speech and images in, text + speech out (frozen SenseVoice / SigLIP2 encoders, Mimi audio codec) | `out/llm/full_sft_768.pth` |

- To set it up on a new PC, follow [RUNBOOK_work_pc.md](RUNBOOK_work_pc.md).
- For every command and flag, see [COMMANDS.md](COMMANDS.md).
- For copy-paste recipes (resume, compare, try without overwriting, the MoE family), see [EXAMPLES.md](EXAMPLES.md).

## Project layout

Every path is relative to the project root, and every script can be started from any folder.

```
launch_llm.sh  launch_vision.sh  launch_omni.sh   one command per training/eval stage (./launch_llm.sh list)
train_all.sh                                       several stages in a row, unattended, resumable
doc/                                               RUN_GUIDE.md (this file), RUNBOOK_work_pc.md, COMMANDS.md, dataset.md
model/          llm.py vision.py omni.py dllm.py config.py lora.py   model code
model/tokenizer*.json                              the English tokenizer (shared by all modes)
model/pretrained/                                  frozen encoders: siglip2, SenseVoiceSmall, mimi, campplus, speaker, vad
trainer/<mode>/                                    training scripts;  trainer/common/  shared helpers + TensorBoard monitor
scripts/<mode>/                                    eval, convert, chat, web demos
dataset/<mode>/                                    English training data (+ *_val held-out files)
out/<mode>/<name>_768[_moe].pth                    trained weights
checkpoints/<mode>/<name>_768_resume.pth           resume states (only for continuing an interrupted run)
eval_out/<mode>/                                   everything evaluation writes: bench/val/tool-call results (*.jsonl),
                                                   omni test mp3s, hf/ = transformers copies (rebuilt when needed)
logs/tensorboard/<mode>/<run>_<date-time>/         training curves
internlm2-1_8b-reward/                             reward model for GRPO / PPO / agent RL
data_pipeline/                                     tool-calling data generator and tests
cloud/brev/                                        scripts to train everything on a rented cloud GPU
transfer/                                          setup_uv.sh (environment), make_transfer.sh (copy to another PC)
tools/                                             make_launchers.py (writes the launchers + .vscode/launch.json),
                                                   make_commands_help.py (the --help appendix of COMMANDS.md)
```

**Training overwrites a weight file with the same name.** Use `--save_weight my_name` (or `--save_dir`) to keep the
existing weights. A stage loads its start point with `--from_weight <name>` from `--from_dir` (default: its own
`out/<mode>/`, or `out/llm/` for the first vision and omni stage).

Outside the project, next to it: `../zh_archive/{llm,vision,omni}/` holds the original Chinese datasets, tokenizer
and checkpoints, which are never used here. `../cloud_results/` holds what the cloud run downloaded.

## Environment

- Linux: `bash transfer/setup_uv.sh` makes `.venv-deumodels/` with Python 3.11, torch 2.6.0 (CUDA 12.4), transformers
  4.57.6, datasets 3.6.0, tensorboard and lm-eval. The launchers find it on their own.
- With conda instead: `conda activate <env>` and `export PYTHON=$(which python)`.
- The datasets library caches every training file as Arrow files in `.hf_datasets_cache/`. The launchers set this.
  The vision SFT file grows to about 20 GB there the first time, so keep that disk free.

## Training order

```
llm:     pretrain -> sft -> dpo / lora / tool-sft -> agent-rl, grpo, ppo, dllm, distill
         sft / tool-sft / lora -> mopd    (self-distill needs only sft)
         moe-pretrain -> moe-sft          (separate, larger model)
vision:  out/llm/full_sft -> pretrain (projector only) -> sft
omni:    out/llm/full_sft -> t2a -> a2a-proj (projector only) -> a2a

MoE family (optional, _moe file names, after llm moe-sft):
vision:  out/llm/full_sft_768_moe -> moe-pretrain -> moe-sft
omni:    out/llm/full_sft_768_moe -> moe-t2a -> moe-a2a-proj -> moe-a2a
```

Each stage has a launcher command. The launcher picks batch sizes for the GPU (the original recipe on 20 GB or more,
smaller batches below that, tested on an RTX 3080 10 GB), and extra flags override them:
`./launch_llm.sh sft --epochs 1 --save_weight sft_try`.

## English training data

`prepare_english_data.py` builds the data (`--stages pretrain,sft,dpo,rlaif,agent,lora,vlm,val`, default all) from the
originals in `../zh_archive/<mode>/dataset/` and from English HuggingFace datasets.

| File | Source |
|---|---|
| `dataset/llm/pretrain_en.jsonl` | FineWeb-Edu sample-10BT (score >= 3), 200-1200 character chunks, about 1.2 GB |
| `dataset/llm/sft_en.jsonl` | smol-smoltalk + English rows of the original sft_t2t_mini |
| `dataset/llm/dpo_en.jsonl` | UltraFeedback-binarized + English rows of the original dpo.jsonl |
| `dataset/llm/rlaif_en.jsonl` | English prompts (smoltalk + English rows of the original rlaif) |
| `dataset/llm/agent_rl_en.jsonl`, `agent_rl_math_en.jsonl` | generated, English tools |
| `dataset/llm/lora_{identity,medical,exam}_en.jsonl` | English identity Q&A, medalpaca wikidoc, MMLU auxiliary + English exam rows |
| `dataset/llm/toolcall_en*.jsonl`, `toolsft_mix_en.jsonl` | `data_pipeline/make_toolcall_sft.py` and `make_toolsft_mix.py` (seeded, reproducible) |
| `dataset/vision/{pretrain,sft}_i2t_en.parquet` | rows of the originals without Chinese text |
| `dataset/omni/sft_{t2a,a2a}_mini.parquet` | the originals (already English) |

`--stages val` moves held-out rows into `*_val` files. These are never trained on:
- llm: pretrain 5k, sft 2k, dpo 1k, lora 500
- vision: 2k per file
- omni: 500 per file

## Checking a model

- `./launch_llm.sh val --weight <name>`: validation loss and perplexity on held-out rows (lower is better). Results
  are added to `eval_out/llm/val_results.jsonl`.
- `./launch_llm.sh bench --weight <name>`: arc_easy, piqa, openbookqa, hellaswag and social_iqa with lm-eval. Results
  are added to `eval_out/llm/bench_results.jsonl`.
  - Chance level is 25/50/25/25/33 %. A model this small stays close to chance.
  - A difference smaller than about 2x the stderr is noise.
- `./launch_llm.sh toolcall-test`: tool-calling accuracy on held-out, paraphrased and unseen-tool questions.
- `./launch_llm.sh chat`, `./launch_vision.sh eval`, `./launch_omni.sh eval`: generate answers for you to read or
  listen to, with no score.

## Training curves (TensorBoard)

```bash
.venv-deumodels/bin/tensorboard --logdir logs/tensorboard      # then open http://localhost:6006
```
- One folder per run: `logs/tensorboard/<mode>/<run>_<date-time>/`. Each folder also has `metrics.jsonl` with the same
  numbers. `--from_resume 1` continues the latest folder of the same run.
- The CUSTOM SCALARS tab draws train and validation curves together.
- Every trainer logs `train/loss`, `train/acc` (next-token accuracy), `train/ppl` and the learning rate. Every
  `--eval_interval` steps it also logs `val/loss`, `val/acc` and `val/ppl` on the `*_val` file.
- DPO also logs `reward_acc` and `reward_margin`. Omni logs text and audio loss separately.
- dllm, GRPO, PPO and agent RL have no validation set. They log rewards only.
- Flags:
  - `--use_tb 0` turns TensorBoard off, and `--tb_dir` moves it.
  - `--eval_interval 0` turns validation off, and `--val_data_path <file>` picks another validation file.
- `logs/tensorboard/` already holds the curves of the cloud run of every stage.

## Precision note (DPO)

DPO trains with a learning rate of 4e-8. Its weight changes are smaller than fp16 can represent, so a DPO model saved
in fp16 is identical to its start point. `train_dpo.py` therefore saves in fp32, and the eval scripts keep an fp32
checkpoint in fp32.
