"""English benchmark scores of a checkpoint with EleutherAI lm-evaluation-harness (the method in README_en).

    python scripts/llm/eval_bench.py --weight full_sft             # all default tasks, full test sets
    python scripts/llm/eval_bench.py --weight pretrain --limit 500 # quick run: first 500 questions per task
    python scripts/llm/eval_bench.py --weight full_sft --tasks arc_easy,piqa
    python scripts/llm/eval_bench.py --load_from eval_out/llm/hf/<name> # an existing transformers-format model

A native checkpoint (out/llm/<weight>_<hidden>[_moe].pth) is first converted to transformers format in eval_out/llm/hf/<weight>...
(re-converted only when the .pth is newer). Tasks are multiple choice, scored by comparing option log-likelihoods, so
random guessing is the floor: arc_easy 25 %, piqa 50 %, openbookqa 25 %, hellaswag 25 %, social_iqa 33 %. Models of
this size stay near it for a long time; the scores are for comparing your own checkpoints. Mind the stderr: a gap
under ~2x stderr is noise. Results go to eval_out/llm/bench_results.jsonl.
"""
import os
import sys
import json
import time
import argparse
import warnings
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
sys.path.insert(0, ROOT)
os.environ.setdefault('HF_DATASETS_CACHE', os.path.join(ROOT, '.hf_datasets_cache'))

TASKS = 'arc_easy,piqa,openbookqa,hellaswag,social_iqa'
CHANCE = {'arc_easy': .25, 'piqa': .5, 'openbookqa': .25, 'hellaswag': .25, 'social_iqa': 1 / 3}


def pth_dtype(pth):
    """The precision a checkpoint was saved in. DPO weights are float32 (its changes vanish in float16), the rest float16."""
    import torch
    sd = torch.load(pth, map_location='cpu')
    return next(v.dtype for v in sd.values() if v.is_floating_point())


def convert(args):
    import torch
    from model.llm import DeuConfig
    import scripts.llm.convert_model as cm
    moe = '_moe' if args.use_moe else ''
    pth = os.path.join(ROOT, args.save_dir, f'{args.weight}_{args.hidden_size}{moe}.pth')
    if not os.path.exists(pth):
        sys.exit(f'missing {pth}')
    dst = os.path.join(ROOT, 'eval_out', 'llm', 'hf', f'{args.weight}_{args.hidden_size}{moe}')
    if os.path.exists(os.path.join(dst, 'config.json')) and os.path.getmtime(dst + '/config.json') >= os.path.getmtime(pth):
        return dst
    cm.lm_config = DeuConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                                  max_seq_len=8192, use_moe=bool(args.use_moe))
    cwd = os.getcwd()
    os.chdir(ROOT)  # the converter loads the tokenizer from model/ (relative to the project root)
    try:
        cm.convert_torch2transformers(pth, dst, dtype=pth_dtype(pth))
    finally:
        os.chdir(cwd)
    return dst


def hf_dtype(path):
    """Run lm-eval in the precision of the converted model (float32 for DPO, float16 otherwise)."""
    import json
    d = json.load(open(os.path.join(path, 'config.json'))).get('torch_dtype') or json.load(open(os.path.join(path, 'config.json'))).get('dtype')
    return 'float32' if d == 'float32' else 'float16'


def main():
    p = argparse.ArgumentParser(description="DeuModels English benchmarks (lm-evaluation-harness)")
    p.add_argument('--load_from', default='model', type=str, help="model = native torch weights in save_dir, other path = transformers format")
    p.add_argument('--save_dir', default='out/llm', type=str, help='where the .pth weights are')
    p.add_argument('--results_dir', default='eval_out/llm', type=str, help='where bench_results.jsonl is appended')
    p.add_argument('--weight', default='full_sft', type=str)
    p.add_argument('--hidden_size', default=768, type=int)
    p.add_argument('--num_hidden_layers', default=8, type=int)
    p.add_argument('--use_moe', default=0, type=int, choices=[0, 1])
    p.add_argument('--tasks', default=TASKS, type=str, help=f"comma list (default {TASKS}); see `lm_eval ls tasks`")
    p.add_argument('--limit', default=None, type=float, help="questions per task (or fraction < 1); default all")
    p.add_argument('--chat_template', default='auto', choices=['auto', 'on', 'off'], help="auto = off for pretrain weights, else on")
    p.add_argument('--batch_size', default='16', type=str, help="number or 'auto'")
    p.add_argument('--device', default='cuda', type=str)
    args = p.parse_args()

    path = convert(args) if args.load_from == 'model' else os.path.abspath(args.load_from)
    label = args.weight + ('_moe' if args.use_moe else '') if args.load_from == 'model' else args.load_from
    chat = args.chat_template == 'on' or (args.chat_template == 'auto' and 'pretrain' not in label)
    limit = int(args.limit) if args.limit and args.limit >= 1 else args.limit

    import lm_eval
    t0 = time.time()
    out = lm_eval.simple_evaluate(model='hf', model_args=f'pretrained={path},dtype={hf_dtype(path)}', tasks=args.tasks.split(','),
                                  batch_size=args.batch_size, device=args.device, limit=limit, apply_chat_template=chat)
    rows = []
    print(f'\n[{label}] chat_template={chat} limit={limit}  ({time.time() - t0:.0f}s)')
    print(f'{"task":<12} {"acc":>7} {"acc_norm":>9} {"stderr":>7} {"chance":>7}')
    for task, r in out['results'].items():
        acc, accn, se = r.get('acc,none'), r.get('acc_norm,none'), r.get('acc_stderr,none')
        fmt = lambda v: f'{100 * v:.1f}' if isinstance(v, (int, float)) else '-'
        print(f'{task:<12} {fmt(acc):>7} {fmt(accn):>9} {fmt(se):>7} {fmt(CHANCE.get(task)):>7}')
        rows.append({'task': task, 'acc': acc, 'acc_norm': accn, 'acc_stderr': se})
    os.makedirs(os.path.join(ROOT, args.save_dir), exist_ok=True)
    os.makedirs(os.path.join(ROOT, args.results_dir), exist_ok=True)
    with open(os.path.join(ROOT, args.results_dir, 'bench_results.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'model': label, 'chat_template': chat,
                            'limit': limit, 'results': rows}) + '\n')


if __name__ == '__main__':
    main()
