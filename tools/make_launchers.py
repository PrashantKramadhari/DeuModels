"""Writes the launch scripts and the VS Code debug configurations from one table of stages.

Edit the STAGES table below, then run from the project root:

    python tools/make_launchers.py

It writes:
  launch_llm.sh, launch_vision.sh, launch_omni.sh     ./launch_<mode>.sh list  /  ./launch_<mode>.sh <stage> [extra args]
  .vscode/launch.json    one "Run / Debug" entry per stage (Run and Debug panel, pick the entry)

Each stage is one script with its default arguments. Extra arguments you type after the stage name are added last,
so they override the defaults (argparse keeps the last value of a flag).
"""
import json
import os
import shlex
import stat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# stage name -> (mode, script path under the project root, default arguments, one-line description)
LLM = 'llm'
# The arguments here are the full-size recipe (the trainers' own defaults = the original author's 24 GB settings).
# SMALL_GPU below adds smaller batch sizes for GPUs under 20 GB.
STAGES = {
    LLM: [
        ('pretrain', 'trainer/llm/train_pretrain.py', [],
         'Pretrain from scratch on pretrain_en -> out/llm/pretrain_768.pth'),
        ('sft', 'trainer/llm/train_full_sft.py', [],
         'Chat fine-tune on sft_en: pretrain -> full_sft'),
        ('moe-pretrain', 'trainer/llm/train_pretrain.py', ['--use_moe', '1'],
         'MoE model (4 experts, 198M parameters): pretrain from scratch -> out/llm/pretrain_768_moe.pth'),
        ('moe-sft', 'trainer/llm/train_full_sft.py', ['--use_moe', '1'],
         'MoE chat fine-tune: pretrain_768_moe -> full_sft_768_moe'),
        ('tool-sft', 'trainer/llm/train_full_sft.py',
         ['--from_weight', 'full_sft', '--save_weight', 'toolsft',
          '--data_path', 'dataset/llm/toolsft_mix_en.jsonl', '--val_data_path', 'dataset/llm/toolcall_en_val.jsonl',
          '--epochs', '2', '--batch_size', '16', '--learning_rate', '2e-5', '--max_seq_len', '768',
          '--eval_interval', '200', '--save_interval', '500'],
         'Tool-calling fine-tune: full_sft -> toolsft (needs dataset/llm/toolsft_mix_en.jsonl)'),
        ('dpo', 'trainer/llm/train_dpo.py', [],
         'Preference tuning on dpo_en: full_sft -> dpo'),
        ('lora', 'trainer/llm/train_lora.py', [],
         'Medical LoRA adapter on lora_medical_en: full_sft -> lora_medical (under 1 MB)'),
        ('agent-rl', 'trainer/llm/train_agent.py', ['--from_weight', 'toolsft'],
         'Agentic RL with tools (CISPO): toolsft -> agent; uses the internlm2-1_8b-reward model'),
        ('grpo', 'trainer/llm/train_grpo.py', [],
         'GRPO reinforcement learning on rlaif_en'),
        ('ppo', 'trainer/llm/train_ppo.py', [],
         'PPO reinforcement learning on rlaif_en'),
        ('distill', 'trainer/llm/train_distillation.py', [],
         'Distillation: a MoE teacher teaches the dense student (the teacher weights must exist first)'),
        ('dllm', 'trainer/llm/train_dllm.py', [],
         'Diffusion language model from full_sft: fills in masked tokens instead of writing left to right'),
        ('bench', 'scripts/llm/eval_bench.py', ['--save_dir', 'out/llm', '--weight', 'full_sft'],
         'Five multiple-choice benchmarks. Another model: add --weight <name> (e.g. --weight toolsft)'),
        ('toolcall-test', 'data_pipeline/measure_toolcall.py', [],
         'Three tool-calling tests on the tool model (held-out, paraphrased, unseen tools)'),
        ('val', 'scripts/llm/eval_val.py', [],
         'Validation loss / perplexity of a checkpoint (default full_sft on sft_en_val)'),
        ('chat', 'scripts/llm/eval_llm.py', [],
         'Chat with a checkpoint in the terminal (default full_sft)'),
    ],
    'vision': [
        ('pretrain', 'trainer/vision/train_pretrain_vlm.py', [],
         'Stage 1, image captions: trains the projector only; full_sft -> out/vision/pretrain_vlm_768.pth'),
        ('sft', 'trainer/vision/train_sft_vlm.py', [],
         'Stage 2, image conversations: pretrain_vlm -> sft_vlm'),
        ('eval', 'scripts/vision/eval_vlm.py', [],
         'Describe the test images in dataset/vision/eval_images (default sft_vlm)'),
        ('convert', 'scripts/vision/convert_vlm.py', [],
         'Convert sft_vlm to transformers format in eval_out/vision/hf/ (for the web demo)'),
        # MoE variant: the same two stages on the MoE text model (needs out/llm/full_sft_768_moe.pth). The files get a
        # _moe suffix, so the dense vision weights are not touched.
        ('moe-pretrain', 'trainer/vision/train_pretrain_vlm.py', ['--use_moe', '1'],
         'MoE stage 1: full_sft_768_moe -> out/vision/pretrain_vlm_768_moe.pth'),
        ('moe-sft', 'trainer/vision/train_sft_vlm.py', ['--use_moe', '1'],
         'MoE stage 2: pretrain_vlm_768_moe -> sft_vlm_768_moe'),
        ('moe-eval', 'scripts/vision/eval_vlm.py', ['--use_moe', '1'],
         'Describe the test images with the MoE vision model (default sft_vlm_768_moe)'),
    ],
    'omni': [
        ('t2a', 'trainer/omni/train_sft_omni.py',
         ['--data_path', 'dataset/omni/sft_t2a_mini.parquet', '--epochs', '1', '--learning_rate', '5e-4',
          '--batch_size', '40', '--max_seq_len', '512', '--from_weight', 'full_sft', '--from_dir', 'out/llm',
          '--save_weight', 'sft_t2a'],
         'Stage 1, text in -> speech out: full_sft -> out/omni/sft_t2a_768.pth'),
        ('a2a-proj', 'trainer/omni/train_sft_omni.py',
         ['--data_path', 'dataset/omni/sft_a2a_mini.parquet', '--epochs', '1', '--learning_rate', '5e-4',
          '--batch_size', '40', '--max_seq_len', '640', '--mode', 'audio_proj', '--from_weight', 'sft_t2a',
          '--from_dir', 'out/omni', '--save_weight', 'sft_a2a_proj'],
         'Stage 2, speech in: trains the audio projector only; sft_t2a -> sft_a2a_proj'),
        ('a2a', 'trainer/omni/train_sft_omni.py',
         ['--data_path', 'dataset/omni/sft_a2a_mini.parquet', '--epochs', '1', '--learning_rate', '2e-5',
          '--batch_size', '16', '--max_seq_len', '768', '--from_weight', 'sft_a2a_proj', '--from_dir', 'out/omni',
          '--save_weight', 'sft_omni'],
         'Stage 3, speech in -> speech out, whole model: sft_a2a_proj -> sft_omni'),
        ('eval', 'scripts/omni/eval_omni.py', [],
         'Answer text and spoken test questions with speech, mp3s in eval_out/omni/output_audio (default sft_omni)'),
        ('convert', 'scripts/omni/convert_omni.py', [],
         'Convert sft_omni to transformers format in eval_out/omni/hf/ (for the web demos)'),
    ],
}
# Omni MoE variant: the three omni training stages with --use_moe 1 (needs out/llm/full_sft_768_moe.pth). Same data and
# recipe; files get a _moe suffix (sft_t2a_768_moe.pth, ...), so the dense omni weights are not touched.
_OMNI_MOE_DESC = {'t2a': 'MoE stage 1: full_sft_768_moe -> out/omni/sft_t2a_768_moe.pth',
                  'a2a-proj': 'MoE stage 2: sft_t2a_768_moe -> sft_a2a_proj_768_moe',
                  'a2a': 'MoE stage 3: sft_a2a_proj_768_moe -> sft_omni_768_moe'}
STAGES['omni'] += [('moe-' + n, script, args + ['--use_moe', '1'], _OMNI_MOE_DESC[n])
                   for n, script, args, _ in STAGES['omni'] if n in _OMNI_MOE_DESC]
STAGES['omni'].append(('moe-eval', 'scripts/omni/eval_omni.py', ['--use_moe', '1'],
                       'Answer the test questions with the MoE omni model (default sft_omni_768_moe)'))

# Extra arguments for a GPU with less than 20 GB (measured on an RTX 3080 10 GB; the full recipe runs out of memory
# there). They come after the stage's own arguments, so they win; arguments typed on the command line win over both.
# The launcher picks the profile from nvidia-smi; DEU_GPU=small or DEU_GPU=full forces one.
SMALL_GPU = {
    (LLM, 'moe-pretrain'): ['--batch_size', '16', '--accumulation_steps', '16'],
    (LLM, 'moe-sft'): ['--batch_size', '8', '--accumulation_steps', '2'],
    (LLM, 'distill'): ['--batch_size', '16', '--accumulation_steps', '2'],
    (LLM, 'dllm'): ['--batch_size', '8', '--accumulation_steps', '4'],
    (LLM, 'agent-rl'): ['--batch_size', '1', '--num_generations', '2', '--max_seq_len', '512', '--max_gen_len', '384',
                        '--max_total_len', '1024'],
    (LLM, 'grpo'): ['--batch_size', '1', '--num_generations', '4', '--max_gen_len', '512'],
    (LLM, 'ppo'): ['--batch_size', '1', '--mini_batch_size', '1', '--max_gen_len', '512'],
    ('omni', 't2a'): ['--batch_size', '8'],
    ('omni', 'a2a-proj'): ['--batch_size', '8'],
    ('omni', 'a2a'): ['--batch_size', '4'],
    ('omni', 'moe-t2a'): ['--batch_size', '4'],   # 8 runs out of memory on 10 GB (315M MoE model + optimizer)
    ('omni', 'moe-a2a-proj'): ['--batch_size', '8'],
    ('omni', 'moe-a2a'): ['--batch_size', '4'],
}
MODE_TITLES = {LLM: 'LLM (text model)', 'vision': 'vision model (image + text)', 'omni': 'omni model (speech + image + text)'}


def write_shell(mode):
    rows = STAGES[mode]
    width = max(len(r[0]) for r in rows)
    lines = [
        '#!/usr/bin/env bash',
        f'# DeuModels, {MODE_TITLES[mode]}: list the stages, or run one.',
        '# GENERATED by tools/make_launchers.py. Change the stage table there, then run that script again.',
        '#',
        f'#   ./launch_{mode}.sh list                 show every stage',
        f'#   ./launch_{mode}.sh <stage> [args...]    run one stage; extra args override its defaults',
        '#',
        '# Interpreter: $PYTHON if set, else .venv-deumodels/bin/python if it exists, else python3.',
        '# The datasets cache: $HF_DATASETS_CACHE if set, else .hf_datasets_cache/ in the project.',
        '# GPU profile: "full" (the full-size recipe) on a GPU with 20 GB or more, "small" (smaller batches, see SMALL_GPU in',
        '# tools/make_launchers.py) below that. DEU_GPU=small or DEU_GPU=full forces one.',
        'set -euo pipefail',
        'ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'cd "$ROOT"',
        'if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"',
        'elif [ -x "$ROOT/.venv-deumodels/bin/python" ]; then PY="$ROOT/.venv-deumodels/bin/python"',
        'else PY=python3; fi',
        'export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$ROOT/.hf_datasets_cache}"',
        'GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)',
        'if [ -z "${DEU_GPU:-}" ]; then',
        '  if [ "${GPU_MB:-0}" -ge 20000 ]; then DEU_GPU=full; else DEU_GPU=small; fi',
        'fi',
        'case "$DEU_GPU" in full|small) ;; *) echo "DEU_GPU must be full or small, not $DEU_GPU"; exit 2 ;; esac',
        '',
        'show() {',
        f'  echo "DeuModels {MODE_TITLES[mode]}. Usage: ./launch_{mode}.sh <stage> [args...]"',
        '  echo "GPU: ${GPU_MB:-?} MB -> profile $DEU_GPU (DEU_GPU=small|full to change it)"',
        '  echo',
    ]
    for name, script, _args, desc in rows:
        lines.append(f'  printf "  %-{width + 2}s %s\\n" {shlex.quote(name)} {shlex.quote(desc)}')
    lines += [
        '}',
        '',
        'if [ $# -eq 0 ] || [ "$1" = list ] || [ "$1" = -h ] || [ "$1" = --help ]; then',
        '  show',
        '  [ $# -eq 0 ] && exit 1',
        '  exit 0',
        'fi',
        'stage="$1"; shift',
        'case "$stage" in',
    ]
    for name, script, args, _desc in rows:
        cmd = ' '.join(shlex.quote(x) for x in [script] + args)
        small = SMALL_GPU.get((mode, name))
        if small:
            sm = ' '.join(shlex.quote(x) for x in small)
            lines.append(f'  {shlex.quote(name)}) S=(); [ "$DEU_GPU" = small ] && S=({sm}) && echo "small-GPU settings: {sm}"')
            lines.append(f'     exec "$PY" {cmd} ${{S[@]+"${{S[@]}}"}} "$@" ;;')
        else:
            lines.append(f'  {shlex.quote(name)}) exec "$PY" {cmd} "$@" ;;')
    lines += [
        '  *) echo "unknown stage: $stage"; echo; show; exit 2 ;;',
        'esac',
        '',
    ]
    path = os.path.join(ROOT, f'launch_{mode}.sh')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print('wrote', path)


def vscode_configs():
    configs = []
    for mode in STAGES:
        for name, script, args, desc in STAGES[mode]:
            configs.append({
                'name': f'{mode.upper()} · {name}',
                'type': 'debugpy',
                'request': 'launch',
                'program': f'${{workspaceFolder}}/{script}',
                'args': args,
                'cwd': '${workspaceFolder}',
                'console': 'integratedTerminal',
                'justMyCode': False,
                'env': {'HF_DATASETS_CACHE': '${workspaceFolder}/.hf_datasets_cache'},
            })
    return {'version': '0.2.0', 'configurations': configs}


def write_vscode():
    d = os.path.join(ROOT, '.vscode')
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, 'launch.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(vscode_configs(), f, indent=2, ensure_ascii=False)
        f.write('\n')
    print('wrote', path)


if __name__ == '__main__':
    for mode in STAGES:
        write_shell(mode)
    write_vscode()
