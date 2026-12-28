# DeuModels command reference (llm · vision · omni)

Start everything from the project root. The easiest way is the launchers: one command per stage, with tested
defaults. Every launcher command below maps to a plain `python <script>` call, and its flags are listed in the
appendix. For worked examples (resume, try without overwriting, compare models, MoE family) see
[EXAMPLES.md](EXAMPLES.md).

```bash
./launch_llm.sh list        # every stage of the text model
./launch_vision.sh list
./launch_omni.sh list
./launch_llm.sh sft --epochs 1 --save_weight my_sft     # extra flags override the stage's defaults
```

- **Interpreter:** `$PYTHON` if set, else `.venv-deumodels/bin/python` (made by `transfer/setup_uv.sh`), else `python3`.
- **Datasets cache:** `$HF_DATASETS_CACHE` if set, else `.hf_datasets_cache/` in the project.
- **GPU profile:** `full` on 20 GB or more, `small` below that. `DEU_GPU=small|full` forces one (see
  RUNBOOK_work_pc.md).
- **Weights:** `out/<mode>/<save_weight>_768[_moe].pth`. **Training overwrites a file with the same name.**
- **Evaluation output:** `eval_out/<mode>/`.

## 1. Text model (llm)

### Training
```bash
./launch_llm.sh pretrain        # trainer/llm/train_pretrain.py                 -> out/llm/pretrain_768.pth
./launch_llm.sh sft             # trainer/llm/train_full_sft.py (from pretrain) -> full_sft
./launch_llm.sh moe-pretrain    # --use_moe 1: 198M MoE model from scratch      -> pretrain_768_moe
./launch_llm.sh moe-sft         #                                               -> full_sft_768_moe
./launch_llm.sh tool-sft        # tool calling, full_sft + toolsft_mix_en       -> toolsft
./launch_llm.sh dpo             # preference tuning (saved in fp32)             -> dpo
./launch_llm.sh lora            # medical LoRA adapter                          -> lora_medical
./launch_llm.sh lora --data_path dataset/llm/lora_identity_en.jsonl --lora_name lora_identity
./launch_llm.sh agent-rl        # tool-use RL from toolsft (reward model: internlm2-1_8b-reward) -> agent
./launch_llm.sh grpo            # GRPO/CISPO on rlaif_en                        -> grpo  (--loss_type grpo for plain GRPO)
./launch_llm.sh ppo             # PPO on rlaif_en                               -> ppo_actor
./launch_llm.sh distill         # MoE teacher full_sft_768_moe -> dense student -> full_dist
./launch_llm.sh distill-reverse # same, with reverse KL(student || teacher)     -> full_dist_reverse
./launch_llm.sh self-distill    # teacher = frozen copy of full_sft             -> self_dist  (also: self-distill-reverse)
./launch_llm.sh mopd            # student writes, general/tool/medical teacher grades -> mopd  (also: mopd-reverse)
./launch_llm.sh dllm            # diffusion LM from full_sft                    -> dllm
nohup ./train_all.sh > logs/train_all.log 2>&1 &     # moe-pretrain, moe-sft, distill, agent-rl, then moe-all and kd (STAGES="mode:stage ..." for others)
DRY=1 STAGES=moe-all ./train_all.sh                  # show a plan without starting it (groups: vision-moe, omni-moe, moe-all)
STAGES=kd ./train_all.sh                             # MOPD and self-distillation, forward and reverse KL, plus distill-reverse
python trainer/llm/train_tokenizer_en.py --install    # retrain the English tokenizer (never needed for normal training)
```
Flags every trainer has:
- `--from_weight NAME` and `--save_weight NAME`
- `--save_dir DIR`
- `--from_resume 1`
- `--epochs N`, `--batch_size N`, `--accumulation_steps N`
- `--use_moe 1`, `--use_compile 1`
- `--use_tb 0`, `--eval_interval N`

For several GPUs: `torchrun --nproc_per_node 2 trainer/llm/train_full_sft.py ...`

### Testing
```bash
./launch_llm.sh val --weight full_sft --data sft     # validation loss/perplexity -> eval_out/llm/val_results.jsonl
./launch_llm.sh bench --weight full_sft              # 5 lm-eval benchmarks       -> eval_out/llm/bench_results.jsonl
./launch_llm.sh bench --weight full_sft --use_moe 1 --limit 500    # MoE, first 500 questions per task
./launch_llm.sh toolcall-test                        # tool calling of toolsft    -> eval_out/llm/toolcall_<name>.jsonl
./launch_llm.sh toolcall-test --weight_path out/llm/agent_768.pth
./launch_llm.sh chat --weight full_sft               # [0] fixed test prompts, [1] chat
./launch_llm.sh chat --weight full_sft --lora_weight lora_medical
python scripts/llm/eval_dllm.py --weight dllm        # diffusion LM
python scripts/llm/convert_model.py --weight full_sft   # -> eval_out/llm/hf/full_sft_768 (transformers format)
```

### Demos and serving
These need a transformers copy in `eval_out/llm/hf/`, made by `convert_model.py` or `bench`.
```bash
streamlit run scripts/llm/web_demo.py                # chat UI
python scripts/llm/serve_openai_api.py --weight full_sft   # OpenAI-compatible API on :8998 (client: scripts/llm/chat_api.py)
python scripts/llm/web_dllm.py                       # diffusion LM visualiser on :5001
python scripts/llm/chat_dllm.py                      # diffusion LM console chat
```

## 2. Vision model
```bash
./launch_vision.sh pretrain     # projector only, from out/llm/full_sft -> out/vision/pretrain_vlm_768.pth
./launch_vision.sh sft          # from pretrain_vlm                     -> sft_vlm
./launch_vision.sh eval         # describes every image in dataset/vision/eval_images
./launch_vision.sh eval --image_dir /path/to/images
./launch_vision.sh convert      # -> eval_out/vision/hf/sft_vlm_768
python scripts/vision/web_demo_vlm.py                # gradio UI over eval_out/vision/hf
```
MoE variant, on the MoE text model `out/llm/full_sft_768_moe.pth` (files get a `_moe` suffix; the dense ones stay):
```bash
./launch_vision.sh moe-pretrain   # -> out/vision/pretrain_vlm_768_moe.pth
./launch_vision.sh moe-sft        # -> sft_vlm_768_moe
./launch_vision.sh moe-eval       # describe the test images with it
STAGES=vision-moe nohup ./train_all.sh > logs/train_all.log 2>&1 &    # both training stages unattended
```
The first vision SFT run builds an Arrow cache of about 20 GB in `.hf_datasets_cache/`. This happens once.

## 3. Omni model (speech)
```bash
./launch_omni.sh t2a            # text -> speech, from out/llm/full_sft -> out/omni/sft_t2a_768.pth
./launch_omni.sh a2a-proj       # speech in, audio projector only       -> sft_a2a_proj
./launch_omni.sh a2a            # speech in -> speech out, whole model  -> sft_omni
./launch_omni.sh eval --mode 0  # text -> text + speech (mp3s in eval_out/omni/output_audio)
./launch_omni.sh eval --mode 2  # spoken questions from dataset/omni/eval_omni
./launch_omni.sh eval --mode -1 # every mode (1 multi-turn, 3 voice cloning, 4 image -> speech, 5 image + speech)
./launch_omni.sh eval --decode_audio 0     # text only, faster
./launch_omni.sh convert        # -> eval_out/omni/hf/sft_omni_768
python scripts/omni/web_demo_omni.py       # gradio UI on :8888
python scripts/omni/webui/web_demo.py      # realtime voice web UI (flask) on :7860
```
MoE variant, on the MoE text model `out/llm/full_sft_768_moe.pth` (same data and recipe, `_moe` file names):
```bash
./launch_omni.sh moe-t2a          # -> out/omni/sft_t2a_768_moe.pth
./launch_omni.sh moe-a2a-proj     # -> sft_a2a_proj_768_moe
./launch_omni.sh moe-a2a          # -> sft_omni_768_moe
./launch_omni.sh moe-eval --mode 0
STAGES=omni-moe nohup ./train_all.sh > logs/train_all.log 2>&1 &      # the three training stages unattended
```

## 4. Data
```bash
python prepare_english_data.py                     # rebuild every English file (needs ../zh_archive originals)
python prepare_english_data.py --stages sft,dpo    # only some (pretrain, sft, dpo, rlaif, agent, lora, vlm, val)
python data_pipeline/make_toolcall_sft.py          # tool-calling data (seed 11)
python data_pipeline/make_toolsft_mix.py           # tool + chat mix for tool-sft (seed 3)
./download_all.sh                                  # only on a PC without the data: encoders + originals from HuggingFace
```

## 5. Tools
```bash
python tools/make_launchers.py       # after changing a stage: rewrites launch_*.sh and .vscode/launch.json
python tools/make_commands_help.py   # rewrites the appendix below
python tools/make_debug_data.py      # tiny data for the VS Code debug entries (dataset/<mode>/debug/)
bash transfer/make_transfer.sh <dir> # copy the project to another PC
.venv-deumodels/bin/tensorboard --logdir logs/tensorboard
```
In VS Code, `Run and Debug` lists every launcher stage, set up for stepping through the code: training entries use
tiny data (made automatically before the first run) and save only to `debug_out/<mode>/debug_*`, so
debugging never replaces real weights; evaluation entries use a few samples and also write to `debug_out/`.
Clean up with `rm -rf debug_out checkpoints/*/debug_*` (the resume states are about 1 GB each). See EXAMPLES.md,
section 12.

---------------------------------------------------------------------------------------------------
## Appendix: full `--help` of every script

Generated by `python tools/make_commands_help.py`. Click a script to open its flags.

<details><summary><code>trainer/llm/train_pretrain.py</code></summary>

```
usage: train_pretrain.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                         [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--warmup_ratio WARMUP_RATIO]
                         [--device DEVICE] [--dtype DTYPE] [--num_workers NUM_WORKERS]
                         [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                         [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                         [--num_hidden_layers NUM_HIDDEN_LAYERS] [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}]
                         [--seed SEED] [--data_path DATA_PATH] [--from_weight FROM_WEIGHT] [--from_resume {0,1}]
                         [--use_tb {0,1}] [--tb_dir TB_DIR] [--eval_interval EVAL_INTERVAL]
                         [--eval_batches EVAL_BATCHES] [--val_data_path VAL_DATA_PATH]
                         [--bench_interval BENCH_INTERVAL] [--bench_limit BENCH_LIMIT] [--bench_tasks BENCH_TASKS]
                         [--use_compile {0,1}]

DeuModels Pretraining

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --warmup_ratio WARMUP_RATIO
                        Linear warmup ratio of total steps, 0 = disabled
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training (Chinese: 1 token ≈ 1.5~1.7 chars)
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --seed SEED           Random seed (under DDP each rank uses seed+rank, each epoch seed+epoch)
  --data_path DATA_PATH
                        Pretraining data path
  --from_weight FROM_WEIGHT
                        Weights to train from; none = from scratch
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --eval_interval EVAL_INTERVAL
                        Validate every N steps and at the end of each epoch; 0 = no validation
  --eval_batches EVAL_BATCHES
                        Validation batches per evaluation (same rows every time); 0 = whole file
  --val_data_path VAL_DATA_PATH
                        Validation file; '' = <data_path>_val next to the training file, 'none' = off
  --bench_interval BENCH_INTERVAL
                        Run quick lm-eval benchmarks every N steps and at the end of each epoch; 0 = off (e.g. 2000)
  --bench_limit BENCH_LIMIT
                        Questions per task for the quick benchmarks (same first N every time; 200 = ~30 s, stderr ~3
                        points)
  --bench_tasks BENCH_TASKS
                        Comma list of lm-eval tasks for the quick benchmarks
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
```
</details>

<details><summary><code>trainer/llm/train_full_sft.py</code></summary>

```
usage: train_full_sft.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                         [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--warmup_ratio WARMUP_RATIO]
                         [--device DEVICE] [--dtype DTYPE] [--num_workers NUM_WORKERS]
                         [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                         [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                         [--num_hidden_layers NUM_HIDDEN_LAYERS] [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}]
                         [--seed SEED] [--data_path DATA_PATH] [--from_weight FROM_WEIGHT] [--from_resume {0,1}]
                         [--use_tb {0,1}] [--tb_dir TB_DIR] [--eval_interval EVAL_INTERVAL]
                         [--eval_batches EVAL_BATCHES] [--val_data_path VAL_DATA_PATH] [--use_compile {0,1}]

DeuModels Full SFT

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --warmup_ratio WARMUP_RATIO
                        Linear warmup ratio of total steps, 0 = disabled
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training (Chinese: 1 token ≈ 1.5~1.7 chars)
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --seed SEED           Random seed (under DDP each rank uses seed+rank, each epoch seed+epoch)
  --data_path DATA_PATH
                        Training data path
  --from_weight FROM_WEIGHT
                        Weights to train from; none = no initial weights
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --eval_interval EVAL_INTERVAL
                        Validate every N steps and at the end of each epoch; 0 = no validation
  --eval_batches EVAL_BATCHES
                        Validation batches per evaluation (same rows every time); 0 = whole file
  --val_data_path VAL_DATA_PATH
                        Validation file; '' = <data_path>_val next to the training file, 'none' = off
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
```
</details>

<details><summary><code>trainer/llm/train_dpo.py</code></summary>

```
usage: train_dpo.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS] [--batch_size BATCH_SIZE]
                    [--learning_rate LEARNING_RATE] [--warmup_ratio WARMUP_RATIO] [--device DEVICE] [--dtype DTYPE]
                    [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                    [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                    [--num_hidden_layers NUM_HIDDEN_LAYERS] [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}]
                    [--data_path DATA_PATH] [--from_weight FROM_WEIGHT] [--from_resume {0,1}] [--beta BETA]
                    [--use_tb {0,1}] [--tb_dir TB_DIR] [--eval_interval EVAL_INTERVAL] [--eval_batches EVAL_BATCHES]
                    [--val_data_path VAL_DATA_PATH] [--use_compile {0,1}]

DeuModels DPO (Direct Preference Optimization)

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate (<=5e-8 recommended to avoid forgetting)
  --warmup_ratio WARMUP_RATIO
                        Linear warmup ratio of total steps, 0 = disabled
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training (Chinese: 1 token ≈ 1.5~1.7 chars)
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --data_path DATA_PATH
                        DPO training data path
  --from_weight FROM_WEIGHT
                        Weights to train from
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --beta BETA           DPO beta parameter
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --eval_interval EVAL_INTERVAL
                        Validate every N steps and at the end of each epoch; 0 = no validation
  --eval_batches EVAL_BATCHES
                        Validation batches per evaluation (same rows every time); 0 = whole file
  --val_data_path VAL_DATA_PATH
                        Validation file; '' = <data_path>_val next to the training file, 'none' = off
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
```
</details>

<details><summary><code>trainer/llm/train_lora.py</code></summary>

```
usage: train_lora.py [-h] [--save_dir SAVE_DIR] [--lora_rank LORA_RANK] [--lora_alpha LORA_ALPHA]
                     [--lora_name LORA_NAME] [--epochs EPOCHS] [--batch_size BATCH_SIZE]
                     [--learning_rate LEARNING_RATE] [--warmup_ratio WARMUP_RATIO] [--device DEVICE] [--dtype DTYPE]
                     [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                     [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                     [--num_hidden_layers NUM_HIDDEN_LAYERS] [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}]
                     [--data_path DATA_PATH] [--from_weight FROM_WEIGHT] [--from_resume {0,1}] [--use_tb {0,1}]
                     [--tb_dir TB_DIR] [--eval_interval EVAL_INTERVAL] [--eval_batches EVAL_BATCHES]
                     [--val_data_path VAL_DATA_PATH] [--use_compile {0,1}]

DeuModels LoRA Fine-tuning

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --lora_rank LORA_RANK
                        LoRA rank
  --lora_alpha LORA_ALPHA
                        LoRA alpha (defaults to rank, i.e. scaling=1)
  --lora_name LORA_NAME
                        LoRA weight name (e.g. lora_identity/lora_medical)
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --warmup_ratio WARMUP_RATIO
                        Linear warmup ratio of total steps, 0 = disabled
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training (Chinese: 1 token ≈ 1.5~1.7 chars)
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --data_path DATA_PATH
                        LoRA training data path
  --from_weight FROM_WEIGHT
                        Weights to train from, default full_sft
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --eval_interval EVAL_INTERVAL
                        Validate every N steps and at the end of each epoch; 0 = no validation
  --eval_batches EVAL_BATCHES
                        Validation batches per evaluation (same rows every time); 0 = whole file
  --val_data_path VAL_DATA_PATH
                        Validation file; '' = <data_path>_val next to the training file, 'none' = off
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
```
</details>

<details><summary><code>trainer/llm/train_distillation.py</code></summary>

```
usage: train_distillation.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                             [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--warmup_ratio WARMUP_RATIO]
                             [--device DEVICE] [--dtype DTYPE] [--num_workers NUM_WORKERS]
                             [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                             [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--max_seq_len MAX_SEQ_LEN]
                             [--data_path DATA_PATH] [--student_hidden_size STUDENT_HIDDEN_SIZE]
                             [--student_num_layers STUDENT_NUM_LAYERS] [--teacher_hidden_size TEACHER_HIDDEN_SIZE]
                             [--teacher_num_layers TEACHER_NUM_LAYERS] [--student_use_moe {0,1}]
                             [--teacher_use_moe {0,1}] [--from_student_weight FROM_STUDENT_WEIGHT]
                             [--from_teacher_weight FROM_TEACHER_WEIGHT] [--from_resume {0,1}] [--alpha ALPHA]
                             [--kl {forward,reverse}] [--temperature TEMPERATURE] [--use_tb {0,1}] [--tb_dir TB_DIR]
                             [--eval_interval EVAL_INTERVAL] [--eval_batches EVAL_BATCHES]
                             [--val_data_path VAL_DATA_PATH] [--use_compile {0,1}]

DeuModels Knowledge Distillation

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --warmup_ratio WARMUP_RATIO
                        Linear warmup ratio of total steps, 0 = disabled
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training (Chinese: 1 token ≈ 1.5~1.7 chars)
  --data_path DATA_PATH
                        Training data path
  --student_hidden_size STUDENT_HIDDEN_SIZE
                        Student hidden size
  --student_num_layers STUDENT_NUM_LAYERS
                        Student number of layers
  --teacher_hidden_size TEACHER_HIDDEN_SIZE
                        Teacher hidden size
  --teacher_num_layers TEACHER_NUM_LAYERS
                        Teacher number of layers
  --student_use_moe {0,1}
                        Student uses MoE (0=no, 1=yes)
  --teacher_use_moe {0,1}
                        Teacher uses MoE (0=no, 1=yes)
  --from_student_weight FROM_STUDENT_WEIGHT
                        Student initial weights
  --from_teacher_weight FROM_TEACHER_WEIGHT
                        Teacher weights
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --alpha ALPHA         CE loss weight, total loss=alpha*CE+(1-alpha)*KL
  --kl {forward,reverse}
                        KL direction: forward = KL(teacher||student), reverse = KL(student||teacher)
  --temperature TEMPERATURE
                        Distillation temperature (recommended 1.0-2.0)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --eval_interval EVAL_INTERVAL
                        Validate every N steps and at the end of each epoch; 0 = no validation
  --eval_batches EVAL_BATCHES
                        Validation batches per evaluation (same rows every time); 0 = whole file
  --val_data_path VAL_DATA_PATH
                        Validation file; '' = <data_path>_val next to the training file, 'none' = off
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
```
</details>

<details><summary><code>trainer/llm/train_mopd.py</code></summary>

```
usage: train_mopd.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                     [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--temperature TEMPERATURE]
                     [--kl {forward,reverse}] [--max_seq_len MAX_SEQ_LEN] [--max_gen_len MAX_GEN_LEN]
                     [--grad_clip GRAD_CLIP] [--device DEVICE] [--dtype DTYPE] [--log_interval LOG_INTERVAL]
                     [--save_interval SAVE_INTERVAL] [--general_data GENERAL_DATA] [--tool_data TOOL_DATA]
                     [--medical_data MEDICAL_DATA] [--from_weight FROM_WEIGHT] [--general_teacher GENERAL_TEACHER]
                     [--tool_teacher TOOL_TEACHER] [--medical_lora MEDICAL_LORA] [--use_tb {0,1}] [--tb_dir TB_DIR]
                     [--debug_mode]

DeuModels MOPD (multi-teacher on-policy distillation)

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        Prompts per step (all from one domain)
  --learning_rate LEARNING_RATE
                        Learning rate
  --temperature TEMPERATURE
                        Distillation temperature
  --kl {forward,reverse}
                        KL direction
  --max_seq_len MAX_SEQ_LEN
                        Prompt tokens kept
  --max_gen_len MAX_GEN_LEN
                        Longest answer the student writes
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --general_data GENERAL_DATA
                        General prompts
  --tool_data TOOL_DATA
                        Tool prompts
  --medical_data MEDICAL_DATA
                        Medical prompts
  --from_weight FROM_WEIGHT
                        Student initial weights
  --general_teacher GENERAL_TEACHER
                        General teacher (also the LoRA base)
  --tool_teacher TOOL_TEACHER
                        Tool teacher
  --medical_lora MEDICAL_LORA
                        Medical LoRA file
  --use_tb {0,1}        Log to TensorBoard under --tb_dir
  --tb_dir TB_DIR       TensorBoard log folder
  --debug_mode          Print each step's first prompt answer
```
</details>

<details><summary><code>trainer/llm/train_dllm.py</code></summary>

```
usage: train_dllm.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                     [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--device DEVICE] [--dtype DTYPE]
                     [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                     [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                     [--num_hidden_layers NUM_HIDDEN_LAYERS] [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}]
                     [--data_path DATA_PATH] [--from_weight FROM_WEIGHT] [--from_resume {0,1}] [--use_tb {0,1}]
                     [--tb_dir TB_DIR] [--use_compile {0,1}] [--train_qk_only {0,1}]

DeuModels DLLM Full SFT

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --data_path DATA_PATH
                        Training data path
  --from_weight FROM_WEIGHT
                        AR weights to initialize from; none = train from scratch
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
  --train_qk_only {0,1}
                        Train only q_proj and k_proj (0=no, 1=yes)
```
</details>

<details><summary><code>trainer/llm/train_grpo.py</code></summary>

```
usage: train_grpo.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                     [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--device DEVICE] [--dtype DTYPE]
                     [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                     [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                     [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}] [--max_seq_len MAX_SEQ_LEN]
                     [--max_gen_len MAX_GEN_LEN] [--data_path DATA_PATH] [--num_generations NUM_GENERATIONS]
                     [--beta BETA] [--loss_type {grpo,cispo}] [--epsilon EPSILON] [--epsilon_high EPSILON_HIGH]
                     [--from_weight FROM_WEIGHT] [--reward_model_path REWARD_MODEL_PATH] [--from_resume {0,1}]
                     [--use_tb {0,1}] [--tb_dir TB_DIR] [--use_compile {0,1}] [--debug_mode]
                     [--debug_interval DEBUG_INTERVAL] [--thinking_ratio THINKING_RATIO]
                     [--rollout_engine {torch,sglang}] [--sglang_base_url SGLANG_BASE_URL]
                     [--sglang_model_path SGLANG_MODEL_PATH] [--sglang_shared_path SGLANG_SHARED_PATH]

DeuModels GRPO (Group Relative Policy Optimization)

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --max_seq_len MAX_SEQ_LEN
                        Prompt max length
  --max_gen_len MAX_GEN_LEN
                        Max generation length
  --data_path DATA_PATH
                        RLAIF data path
  --num_generations NUM_GENERATIONS
                        Samples generated per prompt
  --beta BETA           KL penalty coefficient
  --loss_type {grpo,cispo}
                        loss type
  --epsilon EPSILON     GRPO's PPO clip epsilon
  --epsilon_high EPSILON_HIGH
                        epsilon upper bound
  --from_weight FROM_WEIGHT
                        Weights to train from
  --reward_model_path REWARD_MODEL_PATH
                        Reward model path
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
  --debug_mode          Print debug samples during training
  --debug_interval DEBUG_INTERVAL
                        debug mode: print a sample every N steps
  --thinking_ratio THINKING_RATIO
                        Probability of enabling thinking (0.0~1.0)
  --rollout_engine {torch,sglang}
                        rollout engine type
  --sglang_base_url SGLANG_BASE_URL
                        SGLang server URL
  --sglang_model_path SGLANG_MODEL_PATH
                        SGLang tokenizer path
  --sglang_shared_path SGLANG_SHARED_PATH
                        SGLang shared storage path
```
</details>

<details><summary><code>trainer/llm/train_ppo.py</code></summary>

```
usage: train_ppo.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS] [--batch_size BATCH_SIZE]
                    [--learning_rate LEARNING_RATE] [--critic_learning_rate CRITIC_LEARNING_RATE] [--device DEVICE]
                    [--dtype DTYPE] [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS]
                    [--grad_clip GRAD_CLIP] [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL]
                    [--hidden_size HIDDEN_SIZE] [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}]
                    [--max_seq_len MAX_SEQ_LEN] [--max_gen_len MAX_GEN_LEN] [--data_path DATA_PATH]
                    [--clip_epsilon CLIP_EPSILON] [--vf_coef VF_COEF] [--kl_coef KL_COEF] [--gamma GAMMA] [--lam LAM]
                    [--cliprange_value CLIPRANGE_VALUE] [--ppo_update_iters PPO_UPDATE_ITERS]
                    [--early_stop_kl EARLY_STOP_KL] [--mini_batch_size MINI_BATCH_SIZE] [--from_weight FROM_WEIGHT]
                    [--reward_model_path REWARD_MODEL_PATH] [--from_resume {0,1}] [--use_tb {0,1}] [--tb_dir TB_DIR]
                    [--use_compile {0,1}] [--debug_mode] [--debug_interval DEBUG_INTERVAL] [--debug_log_ratio]
                    [--thinking_ratio THINKING_RATIO] [--rollout_engine {torch,sglang}]
                    [--sglang_base_url SGLANG_BASE_URL] [--sglang_model_path SGLANG_MODEL_PATH]
                    [--sglang_shared_path SGLANG_SHARED_PATH]

DeuModels PPO (Proximal Policy Optimization)

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Actor learning rate
  --critic_learning_rate CRITIC_LEARNING_RATE
                        Critic learning rate
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --max_seq_len MAX_SEQ_LEN
                        Prompt max length
  --max_gen_len MAX_GEN_LEN
                        Max generation length
  --data_path DATA_PATH
                        RLAIF data path
  --clip_epsilon CLIP_EPSILON
                        PPO clip parameter
  --vf_coef VF_COEF     Value function coefficient
  --kl_coef KL_COEF     KL divergence penalty coefficient
  --gamma GAMMA         GAE discount factor
  --lam LAM             GAE lambda parameter
  --cliprange_value CLIPRANGE_VALUE
                        Value function clip range
  --ppo_update_iters PPO_UPDATE_ITERS
                        Number of update passes per rollout batch
  --early_stop_kl EARLY_STOP_KL
                        PPO early stop KL threshold
  --mini_batch_size MINI_BATCH_SIZE
                        PPO minibatch size per update
  --from_weight FROM_WEIGHT
                        Weights to train from
  --reward_model_path REWARD_MODEL_PATH
                        Reward model path
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
  --debug_mode          Print debug samples during training
  --debug_interval DEBUG_INTERVAL
                        debug mode: print a sample every N steps
  --debug_log_ratio     Print log_ratio magnitude of the first minibatch of the first round to check ratio≈1
  --thinking_ratio THINKING_RATIO
                        Probability of enabling thinking (0.0~1.0)
  --rollout_engine {torch,sglang}
                        rollout engine type
  --sglang_base_url SGLANG_BASE_URL
                        SGLang server URL
  --sglang_model_path SGLANG_MODEL_PATH
                        SGLang tokenizer path
  --sglang_shared_path SGLANG_SHARED_PATH
                        SGLang shared storage path
```
</details>

<details><summary><code>trainer/llm/train_agent.py</code></summary>

```
usage: train_agent.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                      [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--device DEVICE] [--dtype DTYPE]
                      [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                      [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                      [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}] [--max_seq_len MAX_SEQ_LEN]
                      [--max_gen_len MAX_GEN_LEN] [--max_total_len MAX_TOTAL_LEN] [--data_path DATA_PATH]
                      [--num_generations NUM_GENERATIONS] [--beta BETA] [--loss_type {grpo,cispo}] [--epsilon EPSILON]
                      [--epsilon_high EPSILON_HIGH] [--from_weight FROM_WEIGHT] [--from_resume {0,1}] [--use_tb {0,1}]
                      [--tb_dir TB_DIR] [--use_compile {0,1}] [--debug_mode] [--debug_interval DEBUG_INTERVAL]
                      [--thinking_ratio THINKING_RATIO] [--reward_model_path REWARD_MODEL_PATH]
                      [--rollout_engine {torch,sglang}] [--sglang_base_url SGLANG_BASE_URL]
                      [--sglang_model_path SGLANG_MODEL_PATH] [--sglang_shared_path SGLANG_SHARED_PATH]

DeuModels Agent RL

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Saved weight name
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        Batch size
  --learning_rate LEARNING_RATE
                        Learning rate
  --device DEVICE       Training device
  --dtype DTYPE         Data type bfloat16/float16
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Model hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of model layers
  --use_moe {0,1}       Use MoE
  --max_seq_len MAX_SEQ_LEN
                        Max sequence length
  --max_gen_len MAX_GEN_LEN
                        Max generation length per turn
  --max_total_len MAX_TOTAL_LEN
                        Upper bound on total sequence length for training
  --data_path DATA_PATH
                        Training data path
  --num_generations NUM_GENERATIONS
                        Generations per prompt
  --beta BETA           KL divergence penalty coefficient
  --loss_type {grpo,cispo}
                        loss type
  --epsilon EPSILON     GRPO's PPO clip epsilon
  --epsilon_high EPSILON_HIGH
                        epsilon upper bound
  --from_weight FROM_WEIGHT
                        Name of pretrained weights to load
  --from_resume {0,1}   Resume from checkpoint
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)
  --use_compile {0,1}   Use torch.compile
  --debug_mode          Debug mode
  --debug_interval DEBUG_INTERVAL
                        Debug log interval
  --thinking_ratio THINKING_RATIO
                        Probability of enabling thinking (0.0~1.0)
  --reward_model_path REWARD_MODEL_PATH
                        Reward model path
  --rollout_engine {torch,sglang}
                        rollout engine type
  --sglang_base_url SGLANG_BASE_URL
                        SGLang server URL
  --sglang_model_path SGLANG_MODEL_PATH
                        SGLang tokenizer path
  --sglang_shared_path SGLANG_SHARED_PATH
                        SGLang shared storage path
```
</details>

<details><summary><code>trainer/llm/train_tokenizer_en.py</code></summary>

```
usage: train_tokenizer_en.py [-h] [--n_pretrain N_PRETRAIN] [--n_sft N_SFT] [--install]

Train the English byte-level BPE tokenizer

options:
  -h, --help            show this help message and exit
  --n_pretrain N_PRETRAIN
                        pretrain_en rows to learn from
  --n_sft N_SFT         sft_en conversations to learn from
  --install             copy into model/ (the original is kept in zh_archive/model/)
```
</details>

<details><summary><code>trainer/vision/train_pretrain_vlm.py</code></summary>

```
usage: train_pretrain_vlm.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                             [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--device DEVICE]
                             [--dtype DTYPE] [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS]
                             [--grad_clip GRAD_CLIP] [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL]
                             [--hidden_size HIDDEN_SIZE] [--num_hidden_layers NUM_HIDDEN_LAYERS]
                             [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}] [--data_path DATA_PATH]
                             [--from_weight FROM_WEIGHT] [--from_dir FROM_DIR] [--from_resume {0,1}]
                             [--freeze_llm {0,1,2}] [--use_compile {0,1}] [--use_tb {0,1}] [--tb_dir TB_DIR]
                             [--eval_interval EVAL_INTERVAL] [--eval_batches EVAL_BATCHES]
                             [--val_data_path VAL_DATA_PATH]

DeuModels-V Pretrain

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --data_path DATA_PATH
                        Training data path
  --from_weight FROM_WEIGHT
                        Weights to train from; none = no initial weights
  --from_dir FROM_DIR   Folder of --from_weight: out/llm for the text model, out/vision for earlier stages
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --freeze_llm {0,1,2}  Freeze strategy (0 = fully trainable, 1 = freeze + unfreeze first/last layers, 2 = fully
                        frozen, train proj only)
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, logs/tensorboard/<project>/ (one sub-folder per run)
  --eval_interval EVAL_INTERVAL
                        Validate every N steps and at the end of each epoch; 0 = no validation
  --eval_batches EVAL_BATCHES
                        Validation batches per evaluation (same rows every time); 0 = whole file
  --val_data_path VAL_DATA_PATH
                        Validation file; '' = <data_path>_val next to the training file, 'none' = off
```
</details>

<details><summary><code>trainer/vision/train_sft_vlm.py</code></summary>

```
usage: train_sft_vlm.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                        [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--device DEVICE] [--dtype DTYPE]
                        [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                        [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                        [--num_hidden_layers NUM_HIDDEN_LAYERS] [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}]
                        [--data_path DATA_PATH] [--from_weight FROM_WEIGHT] [--from_dir FROM_DIR]
                        [--from_resume {0,1}] [--freeze_llm {0,1,2}] [--use_compile {0,1}] [--use_tb {0,1}]
                        [--tb_dir TB_DIR] [--eval_interval EVAL_INTERVAL] [--eval_batches EVAL_BATCHES]
                        [--val_data_path VAL_DATA_PATH]

DeuModels-V SFT

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --data_path DATA_PATH
                        Training data path
  --from_weight FROM_WEIGHT
                        Weights to train from; none = no initial weights
  --from_dir FROM_DIR   Folder of --from_weight: out/llm for the text model, out/vision for earlier stages
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --freeze_llm {0,1,2}  Freeze strategy (0 = fully trainable, 1 = freeze + unfreeze first/last layers, 2 = fully
                        frozen, train proj only)
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, logs/tensorboard/<project>/ (one sub-folder per run)
  --eval_interval EVAL_INTERVAL
                        Validate every N steps and at the end of each epoch; 0 = no validation
  --eval_batches EVAL_BATCHES
                        Validation batches per evaluation (same rows every time); 0 = whole file
  --val_data_path VAL_DATA_PATH
                        Validation file; '' = <data_path>_val next to the training file, 'none' = off
```
</details>

<details><summary><code>trainer/omni/train_sft_omni.py</code></summary>

```
usage: train_sft_omni.py [-h] [--save_dir SAVE_DIR] [--save_weight SAVE_WEIGHT] [--epochs EPOCHS]
                         [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE] [--device DEVICE] [--dtype DTYPE]
                         [--num_workers NUM_WORKERS] [--accumulation_steps ACCUMULATION_STEPS] [--grad_clip GRAD_CLIP]
                         [--log_interval LOG_INTERVAL] [--save_interval SAVE_INTERVAL] [--hidden_size HIDDEN_SIZE]
                         [--num_hidden_layers NUM_HIDDEN_LAYERS] [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}]
                         [--data_path DATA_PATH] [--audio_encoder_dir AUDIO_ENCODER_DIR] [--vision_dir VISION_DIR]
                         [--from_weight FROM_WEIGHT] [--from_dir FROM_DIR] [--from_resume {0,1}]
                         [--freeze_backbone {none,all,last1}] [--mode {all,audio_proj,vision_proj}] [--use_tb {0,1}]
                         [--tb_dir TB_DIR] [--eval_interval EVAL_INTERVAL] [--eval_batches EVAL_BATCHES]
                         [--val_data_path VAL_DATA_PATH] [--use_compile {0,1}]

DeuModels-O SFT

options:
  -h, --help            show this help message and exit
  --save_dir SAVE_DIR   Model save directory
  --save_weight SAVE_WEIGHT
                        Prefix of saved weights
  --epochs EPOCHS       Number of epochs
  --batch_size BATCH_SIZE
                        batch size
  --learning_rate LEARNING_RATE
                        Initial learning rate
  --device DEVICE       Training device
  --dtype DTYPE         Mixed precision type
  --num_workers NUM_WORKERS
                        Number of data loader workers
  --accumulation_steps ACCUMULATION_STEPS
                        Gradient accumulation steps
  --grad_clip GRAD_CLIP
                        Gradient clipping threshold
  --log_interval LOG_INTERVAL
                        Logging interval
  --save_interval SAVE_INTERVAL
                        Model save interval
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max truncation length for training
  --use_moe {0,1}       Use MoE architecture
  --data_path DATA_PATH
                        Training data path (parquet)
  --audio_encoder_dir AUDIO_ENCODER_DIR
                        Audio encoder path(SenseVoice)
  --vision_dir VISION_DIR
                        CLIP vision model path
  --from_weight FROM_WEIGHT
                        Weights to train from; none = no initial weights
  --from_dir FROM_DIR   Folder of --from_weight: out/llm for the text model, out/omni for earlier stages
  --from_resume {0,1}   Auto-detect & resume training (0=no, 1=yes)
  --freeze_backbone {none,all,last1}
                        Freeze backbone: none = full training, all = train audio layers only, last1 = train last layer
                        + audio layers
  --mode {all,audio_proj,vision_proj}
                        Training mode: all = full training, audio_proj = train audio_proj only, vision_proj = train
                        only vision_proj
  --use_tb {0,1}        Log to TensorBoard under --tb_dir (0=no, 1=yes)
  --tb_dir TB_DIR       TensorBoard log folder, logs/tensorboard/<project>/ (one sub-folder per run)
  --eval_interval EVAL_INTERVAL
                        Validate every N steps and at the end of each epoch; 0 = no validation
  --eval_batches EVAL_BATCHES
                        Validation batches per evaluation (same rows every time); 0 = whole file
  --val_data_path VAL_DATA_PATH
                        Validation file; '' = <data_path>_val next to the training file, 'none' = off
  --use_compile {0,1}   Use torch.compile acceleration (0=no, 1=yes)
```
</details>

<details><summary><code>scripts/llm/eval_llm.py</code></summary>

```
usage: eval_llm.py [-h] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--weight WEIGHT] [--lora_weight LORA_WEIGHT]
                   [--lora_rank LORA_RANK] [--hidden_size HIDDEN_SIZE] [--num_hidden_layers NUM_HIDDEN_LAYERS]
                   [--use_moe {0,1}] [--inference_rope_scaling] [--max_new_tokens MAX_NEW_TOKENS]
                   [--temperature TEMPERATURE] [--top_p TOP_P] [--open_thinking OPEN_THINKING] [--historys HISTORYS]
                   [--show_speed SHOW_SPEED] [--device DEVICE]

DeuModels model inference & chat

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        Model load path (model = native torch weights, other path = transformers format)
  --save_dir SAVE_DIR   Model weights directory
  --weight WEIGHT       Weight name prefix (pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo)
  --lora_weight LORA_WEIGHT
                        LoRA weight name (None = disabled; options: lora_identity, lora_medical)
  --lora_rank LORA_RANK
                        LoRA rank, must match training (default 16)
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --inference_rope_scaling
                        Enable RoPE position extrapolation (4x, only fixes positional encoding)
  --max_new_tokens MAX_NEW_TOKENS
                        Max generation length (note: not the model's real long-context ability)
  --temperature TEMPERATURE
                        Sampling temperature, controls randomness (0-1, higher = more random)
  --top_p TOP_P         nucleus sampling threshold (0-1)
  --open_thinking OPEN_THINKING
                        Enable adaptive thinking (0=no, 1=yes)
  --historys HISTORYS   Number of history turns to carry (must be even, 0 = no history)
  --show_speed SHOW_SPEED
                        Show decode speed (tokens/s)
  --device DEVICE       Device
```
</details>

<details><summary><code>scripts/llm/eval_val.py</code></summary>

```
usage: eval_val.py [-h] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--results_dir RESULTS_DIR] [--weight WEIGHT]
                   [--lora_weight LORA_WEIGHT] [--lora_rank LORA_RANK] [--hidden_size HIDDEN_SIZE]
                   [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}] [--inference_rope_scaling]
                   [--data {auto,pretrain,sft,both}] [--data_path DATA_PATH] [--max_seq_len MAX_SEQ_LEN]
                   [--max_samples MAX_SAMPLES] [--batch_size BATCH_SIZE] [--device DEVICE]

DeuModels validation loss / perplexity

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        model = native torch weights in save_dir, other path = transformers format
  --save_dir SAVE_DIR   where the .pth weights are
  --results_dir RESULTS_DIR
                        where val_results.jsonl is appended
  --weight WEIGHT       Weight name prefix (pretrain, full_sft, dpo, grpo, ...)
  --lora_weight LORA_WEIGHT
  --lora_rank LORA_RANK
  --hidden_size HIDDEN_SIZE
  --num_hidden_layers NUM_HIDDEN_LAYERS
  --use_moe {0,1}
  --inference_rope_scaling
  --data {auto,pretrain,sft,both}
                        auto = pretrain for pretrain weights, else sft
  --data_path DATA_PATH
                        Custom val file (with --data pretrain or sft to pick the format)
  --max_seq_len MAX_SEQ_LEN
                        0 = the trainer's default for that data
  --max_samples MAX_SAMPLES
                        0 = the whole val file
  --batch_size BATCH_SIZE
  --device DEVICE
```
</details>

<details><summary><code>scripts/llm/eval_bench.py</code></summary>

```
usage: eval_bench.py [-h] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--results_dir RESULTS_DIR] [--weight WEIGHT]
                     [--hidden_size HIDDEN_SIZE] [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}]
                     [--tasks TASKS] [--limit LIMIT] [--chat_template {auto,on,off}] [--batch_size BATCH_SIZE]
                     [--device DEVICE]

DeuModels English benchmarks (lm-evaluation-harness)

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        model = native torch weights in save_dir, other path = transformers format
  --save_dir SAVE_DIR   where the .pth weights are
  --results_dir RESULTS_DIR
                        where bench_results.jsonl is appended
  --weight WEIGHT
  --hidden_size HIDDEN_SIZE
  --num_hidden_layers NUM_HIDDEN_LAYERS
  --use_moe {0,1}
  --tasks TASKS         comma list (default arc_easy,piqa,openbookqa,hellaswag,social_iqa); see `lm_eval ls tasks`
  --limit LIMIT         questions per task (or fraction < 1); default all
  --chat_template {auto,on,off}
                        auto = off for pretrain weights, else on
  --batch_size BATCH_SIZE
                        number or 'auto'
  --device DEVICE
```
</details>

<details><summary><code>scripts/llm/eval_dllm.py</code></summary>

```
usage: eval_dllm.py [-h] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--weight WEIGHT] [--hidden_size HIDDEN_SIZE]
                    [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}] [--max_new_tokens MAX_NEW_TOKENS]
                    [--steps STEPS] [--block_size BLOCK_SIZE] [--temperature TEMPERATURE] [--top_k TOP_K]
                    [--historys HISTORYS] [--device DEVICE]

DeuModels DLLM inference & chat

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        Model load path (model = native torch weights)
  --save_dir SAVE_DIR   Model weights directory
  --weight WEIGHT       Weight name prefix (dllm, dllm_pt)
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --max_new_tokens MAX_NEW_TOKENS
                        Max generation length
  --steps STEPS         Total denoising steps
  --block_size BLOCK_SIZE
                        Tokens per block
  --temperature TEMPERATURE
                        Sampling temperature, controls randomness (0-1, higher = more random)
  --top_k TOP_K         top-k sampling (keep the k most probable tokens)
  --historys HISTORYS   Number of history turns to carry (must be even, 0 = no history)
  --device DEVICE       Device
```
</details>

<details><summary><code>scripts/llm/eval_toolcall.py</code></summary>

```
usage: eval_toolcall.py [-h] [--backend {local,api}] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--weight WEIGHT]
                        [--hidden_size HIDDEN_SIZE] [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}]
                        [--max_new_tokens MAX_NEW_TOKENS] [--temperature TEMPERATURE] [--top_p TOP_P]
                        [--show_speed SHOW_SPEED] [--device DEVICE] [--api_base_url API_BASE_URL] [--api_key API_KEY]
                        [--api_model API_MODEL] [--stream STREAM]

DeuModels ToolCall evaluation

options:
  -h, --help            show this help message and exit
  --backend {local,api}
                        Inference backend (local = local model, api = OpenAI-compatible API)
  --load_from LOAD_FROM
                        Model load path (model = native torch weights, other path = transformers format)
  --save_dir SAVE_DIR   Model weights directory
  --weight WEIGHT       Weight name prefix (pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo)
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --max_new_tokens MAX_NEW_TOKENS
                        Max generation length
  --temperature TEMPERATURE
                        Sampling temperature, controls randomness (0-1, higher = more random)
  --top_p TOP_P         nucleus sampling threshold (0-1)
  --show_speed SHOW_SPEED
                        Show decode speed (tokens/s)
  --device DEVICE       Device
  --api_base_url API_BASE_URL
                        OpenAI-compatible API base_url
  --api_key API_KEY     OpenAI-compatible API api_key
  --api_model API_MODEL
                        API model name used in API requests
  --stream STREAM       API mode: stream output (0=no, 1=yes)
```
</details>

<details><summary><code>scripts/llm/chat_dllm.py</code></summary>

```
usage: chat_dllm.py [-h] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--weight WEIGHT] [--hidden_size HIDDEN_SIZE]
                    [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe USE_MOE] [--max_new_tokens MAX_NEW_TOKENS]
                    [--steps STEPS] [--block_size BLOCK_SIZE] [--temperature TEMPERATURE] [--top_k TOP_K]
                    [--device DEVICE]

DeuModels DLLM TUI Chat

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        tokenizer path
  --save_dir SAVE_DIR   Weights directory
  --weight WEIGHT       Weight prefix name
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --use_moe USE_MOE     Use MoE architecture (0=no, 1=yes)
  --max_new_tokens MAX_NEW_TOKENS
                        Max generation length
  --steps STEPS         Total denoising steps
  --block_size BLOCK_SIZE
                        Tokens per block
  --temperature TEMPERATURE
                        Sampling temperature
  --top_k TOP_K         top-k sampling
  --device DEVICE       Inference device
```
</details>

<details><summary><code>scripts/llm/convert_model.py</code></summary>

```
usage: convert_model.py [-h] [--weight WEIGHT] [--use_moe {0,1}]

Convert out/llm/<weight>_768.pth to transformers format (Qwen3 layout) in eval_out/llm/hf/<weight>_768

options:
  -h, --help       show this help message and exit
  --weight WEIGHT
  --use_moe {0,1}
```
</details>

<details><summary><code>scripts/llm/serve_openai_api.py</code></summary>

```
usage: serve_openai_api.py [-h] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--weight WEIGHT]
                           [--lora_weight LORA_WEIGHT] [--lora_rank LORA_RANK] [--hidden_size HIDDEN_SIZE]
                           [--num_hidden_layers NUM_HIDDEN_LAYERS] [--max_seq_len MAX_SEQ_LEN] [--use_moe {0,1}]
                           [--inference_rope_scaling] [--device DEVICE]

Server for DeuModels

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        Model load path (model = native torch weights, other path = transformers format)
  --save_dir SAVE_DIR   Model weights directory
  --weight WEIGHT       Weight name prefix (pretrain, full_sft, dpo, reason, ppo_actor, grpo, spo)
  --lora_weight LORA_WEIGHT
                        LoRA weight name (None = disabled; options: lora_identity, lora_medical)
  --lora_rank LORA_RANK
                        LoRA rank, must match training (default 16)
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --max_seq_len MAX_SEQ_LEN
                        Max sequence length
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --inference_rope_scaling
                        Enable RoPE position extrapolation (4x, only fixes positional encoding)
  --device DEVICE       Device
```
</details>

<details><summary><code>scripts/vision/eval_vlm.py</code></summary>

```
usage: eval_vlm.py [-h] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--weight WEIGHT] [--hidden_size HIDDEN_SIZE]
                   [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}] [--max_new_tokens MAX_NEW_TOKENS]
                   [--temperature TEMPERATURE] [--top_p TOP_P] [--image_dir IMAGE_DIR] [--show_speed SHOW_SPEED]
                   [--device DEVICE] [--open_thinking OPEN_THINKING]

DeuModels-V Chat

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        Model load path (model = native torch weights, other path = transformers format)
  --save_dir SAVE_DIR   Model weights directory
  --weight WEIGHT       Weight name prefix (pretrain_vlm, sft_vlm)
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --use_moe {0,1}       Use MoE architecture (0=no, 1=yes)
  --max_new_tokens MAX_NEW_TOKENS
                        Max generation length
  --temperature TEMPERATURE
                        Sampling temperature, controls randomness (0-1, higher = more random)
  --top_p TOP_P         nucleus sampling threshold (0-1)
  --image_dir IMAGE_DIR
                        Test image directory
  --show_speed SHOW_SPEED
                        Show decode speed (tokens/s)
  --device DEVICE       Device
  --open_thinking OPEN_THINKING
                        Enable adaptive thinking (0=no, 1=yes)
```
</details>

<details><summary><code>scripts/vision/convert_vlm.py</code></summary>

```
usage: convert_vlm.py [-h] [--weight WEIGHT] [--use_moe {0,1}]

Convert out/vision/<weight>_768.pth to transformers format in eval_out/vision/hf/<weight>_768

options:
  -h, --help       show this help message and exit
  --weight WEIGHT
  --use_moe {0,1}
```
</details>

<details><summary><code>scripts/vision/web_demo_vlm.py</code></summary>

```
usage: web_demo_vlm.py [-h] [--load_from LOAD_FROM] [--vision_model VISION_MODEL] [--temperature TEMPERATURE]
                       [--top_p TOP_P] [--device DEVICE] [--max_seq_len MAX_SEQ_LEN]

Chat with DeuModels-V

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        transformers model scan directory (make one with scripts/vision/convert_vlm.py)
  --vision_model VISION_MODEL
                        Vision encoder path
  --temperature TEMPERATURE
                        Sampling temperature
  --top_p TOP_P         nucleus sampling threshold
  --device DEVICE       Device
  --max_seq_len MAX_SEQ_LEN
                        Max sequence length
```
</details>

<details><summary><code>scripts/omni/eval_omni.py</code></summary>

```
usage: eval_omni.py [-h] [--load_from LOAD_FROM] [--save_dir SAVE_DIR] [--weight WEIGHT] [--hidden_size HIDDEN_SIZE]
                    [--num_hidden_layers NUM_HIDDEN_LAYERS] [--use_moe {0,1}] [--max_new_tokens MAX_NEW_TOKENS]
                    [--temperature TEMPERATURE] [--top_p TOP_P] [--output_dir OUTPUT_DIR] [--device DEVICE]
                    [--audio_dir AUDIO_DIR] [--image_dir IMAGE_DIR] [--open_thinking OPEN_THINKING]
                    [--decode_audio DECODE_AUDIO] [--mode MODE]

DeuModels-O evaluation

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        Model load path (model = native torch weights)
  --save_dir SAVE_DIR   Model weights directory
  --weight WEIGHT       Weight name prefix
  --hidden_size HIDDEN_SIZE
                        Hidden size
  --num_hidden_layers NUM_HIDDEN_LAYERS
                        Number of hidden layers
  --use_moe {0,1}       Use MoE architecture
  --max_new_tokens MAX_NEW_TOKENS
                        Max generation length
  --temperature TEMPERATURE
                        Thinker sampling temperature
  --top_p TOP_P         nucleus sampling threshold
  --output_dir OUTPUT_DIR
                        Output audio directory
  --device DEVICE       Device
  --audio_dir AUDIO_DIR
                        Test audio directory
  --image_dir IMAGE_DIR
                        Test image directory
  --open_thinking OPEN_THINKING
                        Enable thinking mode (0=no, 1=yes) (audio output disabled in thinking mode)
  --decode_audio DECODE_AUDIO
                        Decode audio output (0=no, 1=yes)
  --mode MODE           Eval mode: -1=all 0=text 1=multi 2=audio 3=clone 4=image 5=mix (comma-combined, e.g. 2,5)
```
</details>

<details><summary><code>scripts/omni/convert_omni.py</code></summary>

```
usage: convert_omni.py [-h] [--weight WEIGHT] [--use_moe {0,1}]

Convert out/omni/<weight>_768.pth to transformers format in eval_out/omni/hf/<weight>_768

options:
  -h, --help       show this help message and exit
  --weight WEIGHT
  --use_moe {0,1}
```
</details>

<details><summary><code>scripts/omni/web_demo_omni.py</code></summary>

```
usage: web_demo_omni.py [-h] [--load_from LOAD_FROM] [--audio_encoder AUDIO_ENCODER] [--vision_model VISION_MODEL]
                        [--mimi_path MIMI_PATH] [--device DEVICE] [--asr_device ASR_DEVICE]
                        [--mimi_device MIMI_DEVICE] [--open_thinking {0,1}] [--top_p TOP_P] [--port PORT]

DeuModels-O Gradio Demo

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        transformers model scan directory (make one with scripts/omni/convert_omni.py)
  --audio_encoder AUDIO_ENCODER
  --vision_model VISION_MODEL
  --mimi_path MIMI_PATH
  --device DEVICE
  --asr_device ASR_DEVICE
                        ASR device; auto uses cpu when the main device is MPS, otherwise follows --device
  --mimi_device MIMI_DEVICE
                        Mimi decode device; auto follows --device
  --open_thinking {0,1}
  --top_p TOP_P
  --port PORT
```
</details>

<details><summary><code>scripts/omni/webui/web_demo.py</code></summary>

```
usage: web_demo.py [-h] [--load_from LOAD_FROM] [--device DEVICE] [--port PORT]
                   [--audio_chunk_frames AUDIO_CHUNK_FRAMES] [--audio_overlap AUDIO_OVERLAP]
                   [--max_history_turns MAX_HISTORY_TURNS]

options:
  -h, --help            show this help message and exit
  --load_from LOAD_FROM
                        Model search directory; can contain multiple HF-format models, the WebUI scans them and lets
                        you switch.
  --device DEVICE       Inference device; defaults to cuda when available. Use cpu if VRAM is low or for debugging.
  --port PORT           WebUI Server port; change it if the port is taken or to run multiple instances.
  --audio_chunk_frames AUDIO_CHUNK_FRAMES
                        Mimi frames decoded per streaming chunk; default 4 ≈ 320ms. Raise to 8/12 if WebUI playback
                        stutters, keep 4 for low latency.
  --audio_overlap AUDIO_OVERLAP
                        Overlap frames for chunked Mimi decoding; default 2 reduces boundary artifacts. Usually fine;
                        increase if you hear clicks at boundaries.
  --max_history_turns MAX_HISTORY_TURNS
                        Number of history turns; default 0 (no history) for lower latency and memory. Increase for
                        multi-turn context at extra prefill cost.
```
</details>

<details><summary><code>data_pipeline/make_toolcall_sft.py</code></summary>

```
usage: make_toolcall_sft.py [-h] [--n N] [--n_val N_VAL] [--seed SEED]

Write English tool-calling SFT data (see the docstring)

options:
  -h, --help     show this help message and exit
  --n N          training examples
  --n_val N_VAL  held-out examples
  --seed SEED
```
</details>

<details><summary><code>data_pipeline/make_toolsft_mix.py</code></summary>

```
usage: make_toolsft_mix.py [-h] [--n_chat N_CHAT] [--seed SEED]

options:
  -h, --help       show this help message and exit
  --n_chat N_CHAT  ordinary chat rows to mix in
  --seed SEED
```
</details>

<details><summary><code>data_pipeline/measure_toolcall.py</code></summary>

```
usage: measure_toolcall.py [-h] [--weight_path WEIGHT_PATH] [--label LABEL] [--out_dir OUT_DIR]
                           [--limit_heldout LIMIT_HELDOUT]

Score tool calling on three tests (see the docstring)

options:
  -h, --help            show this help message and exit
  --weight_path WEIGHT_PATH
                        a native .pth checkpoint
  --label LABEL         name for the output file; default = the weight file name
  --out_dir OUT_DIR
  --limit_heldout LIMIT_HELDOUT
                        test 1: only the first N questions (0 = all 300)
```
</details>

<details><summary><code>prepare_english_data.py</code></summary>

```
usage: prepare_english_data.py [-h] [--stages STAGES] [--pretrain_gb PRETRAIN_GB] [--chunk_chars CHUNK_CHARS]
                               [--sft_max_chars SFT_MAX_CHARS] [--dpo_n DPO_N] [--dpo_max_chars DPO_MAX_CHARS]
                               [--rlaif_n RLAIF_N] [--agent_n AGENT_N] [--agent_math_n AGENT_MATH_N] [--exam_n EXAM_N]
                               [--val_pretrain_n VAL_PRETRAIN_N] [--val_sft_n VAL_SFT_N] [--val_dpo_n VAL_DPO_N]
                               [--val_lora_n VAL_LORA_N] [--val_vlm_n VAL_VLM_N] [--val_omni_n VAL_OMNI_N]

options:
  -h, --help            show this help message and exit
  --stages STAGES       comma list of pretrain,sft,dpo,rlaif,agent,lora,vlm,val or all
  --pretrain_gb PRETRAIN_GB
                        size of pretrain_en.jsonl (original mini: 1.2 GB)
  --chunk_chars CHUNK_CHARS
                        max characters per pretrain sample
  --sft_max_chars SFT_MAX_CHARS
  --dpo_n DPO_N
  --dpo_max_chars DPO_MAX_CHARS
  --rlaif_n RLAIF_N
  --agent_n AGENT_N
  --agent_math_n AGENT_MATH_N
  --exam_n EXAM_N
  --val_pretrain_n VAL_PRETRAIN_N
                        rows held out of pretrain_en for validation
  --val_sft_n VAL_SFT_N
                        rows held out of sft_en for validation
  --val_dpo_n VAL_DPO_N
                        pairs held out of dpo_en for validation
  --val_lora_n VAL_LORA_N
                        rows held out of lora_medical_en / lora_exam_en
  --val_vlm_n VAL_VLM_N
                        rows held out of each vision parquet
  --val_omni_n VAL_OMNI_N
                        rows held out of each omni parquet
```
</details>
