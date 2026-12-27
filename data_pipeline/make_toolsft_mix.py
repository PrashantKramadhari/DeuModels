"""Mix the tool-calling examples with ordinary English chat, for the short tool SFT run.

Why mix: if the model only sees tool examples, it can forget how to answer ordinary questions. Half tool data and
half plain chat keeps both. The plain rows come from dataset/llm/sft_en.jsonl; only rows with no tools and
no tool calls are used, so the two halves do not overlap.

Input : dataset/llm/toolcall_en.jsonl    (from make_toolcall_sft.py)
        dataset/llm/sft_en.jsonl
Output: dataset/llm/toolsft_mix_en.jsonl (tool rows + as many plain rows, shuffled with a fixed seed)

Usage (from llm/):  python data_pipeline/make_toolsft_mix.py            (6000 tool + 6000 chat, seed 3)
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(os.path.dirname(HERE), 'dataset', 'llm')


def has_tools(conversations):
    return any(m.get('tools') not in (None, '', '[]') or m.get('tool_calls') for m in conversations)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_chat', type=int, default=6000, help='ordinary chat rows to mix in')
    p.add_argument('--seed', type=int, default=3)
    a = p.parse_args()
    rng = random.Random(a.seed)

    plain = []
    with open(os.path.join(DS, 'sft_en.jsonl'), encoding='utf-8') as f:
        for line in f:
            if line.strip() and not has_tools(json.loads(line)['conversations']):
                plain.append(line.rstrip('\n'))
    chat = rng.sample(plain, a.n_chat)

    with open(os.path.join(DS, 'toolcall_en.jsonl'), encoding='utf-8') as f:
        tools = [line.rstrip('\n') for line in f if line.strip()]

    rows = tools + chat
    rng.shuffle(rows)
    with open(os.path.join(DS, 'toolsft_mix_en.jsonl'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rows) + '\n')
    print(f'plain chat pool {len(plain):,}; wrote {len(rows):,} rows ({len(tools):,} tool + {len(chat):,} chat)')


if __name__ == '__main__':
    main()
