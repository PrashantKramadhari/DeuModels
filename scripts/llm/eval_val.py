"""Validation loss / perplexity of a checkpoint on the held-out English splits.

    python scripts/llm/eval_val.py --weight pretrain              # out/llm/pretrain_768.pth on dataset/llm/pretrain_en_val.jsonl
    python scripts/llm/eval_val.py --weight full_sft --data sft   # out/llm/full_sft_768.pth on dataset/llm/sft_en_val.jsonl
    python scripts/llm/eval_val.py --weight full_sft --data both --lora_weight lora_medical
    python scripts/llm/eval_val.py --load_from eval_out/llm/hf/deumodels-llm   # transformers-format model dir

Loss is the mean token cross-entropy over the tokens the trainer learns from (pretrain: every token, SFT: assistant
tokens only), computed exactly as in training. Perplexity = exp(loss). Lower is better for both; compare checkpoints
on the same data and max_seq_len. Every run is appended to eval_out/llm/val_results.jsonl.
The val files are made by `python prepare_english_data.py --stages val` and are not part of the train files.
"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # every default path is relative to the project root

import os
import json
import math
import time
import random
import argparse
import warnings
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from dataset.llm.lm_dataset import PretrainDataset, SFTDataset
from scripts.llm.eval_llm import init_model
warnings.filterwarnings('ignore')

DATA = {  # name -> (file, dataset class, default max_seq_len = the trainer's default)
    'pretrain': ('dataset/llm/pretrain_en_val.jsonl', PretrainDataset, 340),
    'sft': ('dataset/llm/sft_en_val.jsonl', SFTDataset, 768),
}


@torch.no_grad()
def evaluate(model, loader, device):
    loss_sum, n_tok = 0.0, 0
    for input_ids, labels in loader:
        input_ids, labels = input_ids.to(device), labels.to(device)
        logits = model(input_ids).logits
        x, y = logits[:, :-1].float(), labels[:, 1:]
        loss_sum += F.cross_entropy(x.reshape(-1, x.size(-1)), y.reshape(-1), ignore_index=-100, reduction='sum').item()
        n_tok += (y != -100).sum().item()
    return loss_sum / max(n_tok, 1), n_tok


def main():
    p = argparse.ArgumentParser(description="DeuModels validation loss / perplexity")
    p.add_argument('--load_from', default='model', type=str, help="model = native torch weights in save_dir, other path = transformers format")
    p.add_argument('--save_dir', default='out/llm', type=str, help='where the .pth weights are')
    p.add_argument('--results_dir', default='eval_out/llm', type=str, help='where val_results.jsonl is appended')
    p.add_argument('--weight', default='full_sft', type=str, help="Weight name prefix (pretrain, full_sft, dpo, grpo, ...)")
    p.add_argument('--lora_weight', default='None', type=str)
    p.add_argument('--lora_rank', default=16, type=int)
    p.add_argument('--hidden_size', default=768, type=int)
    p.add_argument('--num_hidden_layers', default=8, type=int)
    p.add_argument('--use_moe', default=0, type=int, choices=[0, 1])
    p.add_argument('--inference_rope_scaling', default=False, action='store_true')
    p.add_argument('--data', default='auto', choices=['auto', 'pretrain', 'sft', 'both'], help="auto = pretrain for pretrain weights, else sft")
    p.add_argument('--data_path', default=None, type=str, help="Custom val file (with --data pretrain or sft to pick the format)")
    p.add_argument('--max_seq_len', default=0, type=int, help="0 = the trainer's default for that data")
    p.add_argument('--max_samples', default=0, type=int, help="0 = the whole val file")
    p.add_argument('--batch_size', default=16, type=int)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    args = p.parse_args()

    names = {'auto': ['pretrain' if 'pretrain' in args.weight else 'sft'], 'both': ['pretrain', 'sft']}.get(args.data, [args.data])
    model, tokenizer = init_model(args)
    label = args.weight if args.load_from == 'model' else args.load_from
    if args.lora_weight != 'None':
        label += f'+{args.lora_weight}'
    for name in names:
        path, cls, default_len = DATA[name]
        path = args.data_path or path
        if not os.path.exists(path):
            print(f'missing {path}: run `python prepare_english_data.py --stages val` first')
            continue
        seq_len = args.max_seq_len or default_len
        random.seed(0)  # SFTDataset adds random system prompts / drops empty <think>: keep it identical across runs
        ds = cls(path, tokenizer, max_length=seq_len)
        if args.max_samples:
            ds = Subset(ds, range(min(args.max_samples, len(ds))))
        t0 = time.time()
        loss, n_tok = evaluate(model, DataLoader(ds, batch_size=args.batch_size), args.device)
        ppl = math.exp(min(loss, 50))
        print(f'[{label}] {name}: val_loss {loss:.4f}  ppl {ppl:.2f}  ({len(ds):,} samples, {n_tok:,} tokens, '
              f'seq_len {seq_len}, {time.time() - t0:.0f}s)')
        os.makedirs(args.save_dir, exist_ok=True)
        os.makedirs(args.results_dir, exist_ok=True)
        with open(os.path.join(args.results_dir, 'val_results.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'model': label, 'use_moe': args.use_moe,
                                'data': os.path.basename(path), 'seq_len': seq_len, 'samples': len(ds), 'tokens': n_tok,
                                'val_loss': round(loss, 5), 'ppl': round(ppl, 3)}) + '\n')


if __name__ == '__main__':
    main()
