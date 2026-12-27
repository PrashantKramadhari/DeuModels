"""Score a model's tool calling on three tests, so you can see whether it really learned to use tools.

    test 1  held-out    the 300 questions kept back from the generated data (same templates as training).
                        Shows the FORMAT is learned.
    test 2  paraphrase  hand-written questions in wording the templates never used. Shows the model understands
                        the request, not only the template.
    test 3  unseen      tools the model was never trained on, with their schemas given in the prompt. Includes
                        questions where NO tool fits: the right answer there is to call nothing.
                        This is the real test of generalization.

For every question the model answers greedily (no sampling, so the result is repeatable). Its <tool_call> blocks are
parsed and compared with the expected calls:
    format   at least one valid <tool_call> JSON block was written
    tool     the same tool names were called (order does not matter)
    exact    the same tools AND the same arguments (values compared after light normalisation: case, spaces)
For the no-tool-fits questions the expected result is "no call", and that counts as correct only if nothing was called.

Usage (from llm/):
    python data_pipeline/measure_toolcall.py                                       # the tool model (default)
    python data_pipeline/measure_toolcall.py --weight_path ../cloud_results/out/llm/full_sft_768.pth
                                                                                   # baseline without tool training
Writes every answer to <out_dir>/toolcall_<label>.jsonl so you can read what the model actually said.
Paths are relative to the project root (the script changes into it), like the other scripts.
"""
import argparse
import json
import os
import re
import sys
import warnings

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)   # project root
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(HERE))
from prepare_english_data import TOOL_SCHEMAS  # noqa: E402

# ----------------------------------------------------------------- test 2: paraphrases (written by hand, not from templates)
# (question, tool names offered, expected calls). Arguments are the values a correct call must contain.
PARAPHRASES = [
    ("Is it raining in Tokyo right now?", ['get_current_weather'], [("get_current_weather", {"location": "Tokyo"})]),
    ("How hot is it in Dubai at the moment?", ['get_current_weather'], [("get_current_weather", {"location": "Dubai"})]),
    ("Give me the clock time over in Sydney.", ['get_current_time'], [("get_current_time", {"timezone": "Australia/Sydney"})]),
    ("What's 12 times 17?", ['calculate_math'], [("calculate_math", {"expression": "12*17"})]),
    ("Work out the value of 2 to the power of 10.", ['calculate_math'], [("calculate_math", {"expression": "2**10"})]),
    ("Turn 26.2 miles into kilometres.", ['unit_converter'], [("unit_converter", {"value": 26.2, "from_unit": "miles", "to_unit": "km"})]),
    ("How many dollars is one euro worth these days?", ['get_exchange_rate'], [("get_exchange_rate", {"from_currency": "EUR", "to_currency": "USD"})]),
    ("Say 'good luck' in Spanish for me.", ['translate_text'], [("translate_text", {"text": "good luck", "target_language": "spanish"})]),
    ("What's the weather like in Berlin, and what's 7 plus 35?", ['get_current_weather', 'calculate_math'],
     [("get_current_weather", {"location": "Berlin"}), ("calculate_math", {"expression": "7+35"})]),
    ("I'm in London. What time is it in Paris?", ['get_current_time'], [("get_current_time", {"timezone": "Europe/Paris"})]),
    ("Hi, how are you doing today?", ['get_current_weather', 'calculate_math'], []),
    ("Can you recommend a good book about history?", ['calculate_math', 'translate_text'], []),
]

# ----------------------------------------------------------------- test 3: tools the training never used
UNSEEN_SCHEMAS = {
    'get_stock_price': {"name": "get_stock_price", "description": "Get the latest share price of a company stock",
                        "parameters": {"type": "object", "properties": {"symbol": {"type": "string", "description": "Ticker symbol, e.g. AAPL"}}, "required": ["symbol"]}},
    'get_news': {"name": "get_news", "description": "Get the latest news headlines about a topic",
                 "parameters": {"type": "object", "properties": {"topic": {"type": "string", "description": "Topic to search for"}}, "required": ["topic"]}},
}
UNSEEN = [  # (question, tool names offered, expected calls; [] = no tool fits)
    ("What is the share price of AAPL today?", ['get_stock_price', 'get_news'], [("get_stock_price", {"symbol": "AAPL"})]),
    ("How much is Tesla stock trading at?", ['get_stock_price', 'get_news'], [("get_stock_price", {"symbol": "TSLA"})]),
    ("Any news about electric cars?", ['get_stock_price', 'get_news'], [("get_news", {"topic": "electric cars"})]),
    ("Show me the latest headlines on climate policy.", ['get_stock_price', 'get_news'], [("get_news", {"topic": "climate policy"})]),
    ("What's the stock price of Microsoft and the news about AI chips?", ['get_stock_price', 'get_news'],
     [("get_stock_price", {"symbol": "MSFT"}), ("get_news", {"topic": "AI chips"})]),
    ("Tell me a joke about cats.", ['get_stock_price', 'get_news'], []),
    ("What is the capital of Canada?", ['get_stock_price', 'get_news'], []),
    ("Write a haiku about the sea.", ['get_stock_price', 'get_news'], []),
]


# ----------------------------------------------------------------- scoring helpers
def norm(v):
    """Compare values loosely: numbers as numbers, text lower-case without spaces and trailing punctuation."""
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return round(float(v), 4)
    if isinstance(v, str):
        s = v.strip().lower().replace(' ', '').rstrip('.?!')
        try: return round(float(s), 4)
        except ValueError: return s
    return v


def args_equal(got, want):
    if set(got) != set(want): return False
    return all(norm(got[k]) == norm(want[k]) for k in want)


def judge(text, calls, want):
    """(format, tool, exact) for one answer. A question with no tool that fits must get NO <tool_call> text at all:
    a malformed call still counts as a call attempt, so it fails."""
    if not want:
        ok = '<tool_call>' not in text
        return ok, ok, ok
    tool_ok, exact_ok = score(calls, want)
    return bool(calls), tool_ok, exact_ok


def parse_calls(text):
    calls, ok = [], False
    for m in re.findall(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL):
        try:
            c = json.loads(m.strip())
        except ValueError:
            continue
        if isinstance(c, dict) and 'name' in c:
            args = c.get('arguments', {})
            if isinstance(args, str):
                try: args = json.loads(args)
                except ValueError: args = None
            if isinstance(args, dict):
                calls.append({'name': str(c['name']), 'arguments': args}); ok = True
    return calls, ok


def score(got_calls, want):
    """Return (tool_ok, exact_ok). want = list of (name, args) or of {'name','arguments'} dicts."""
    want = [(w['name'], w['arguments']) if isinstance(w, dict) else w for w in want]
    if not want:
        return (len(got_calls) == 0), (len(got_calls) == 0)
    names_ok = sorted(c['name'] for c in got_calls) == sorted(n for n, _ in want)
    remaining = list(want); exact = len(got_calls) == len(want)
    for c in got_calls:  # match every expected call to one actual call with the same name and arguments
        hit = next((w for w in remaining if w[0] == c['name'] and args_equal(c['arguments'], w[1])), None)
        if hit is None: exact = False
        else: remaining.remove(hit)
    return names_ok, exact and not remaining


# ----------------------------------------------------------------- running the model
def build_prompt(tokenizer, tools, question):
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)


def run(model, tokenizer, tools, question, max_new_tokens=160):
    import torch
    ids = tokenizer(build_prompt(tokenizer, tools, question), return_tensors='pt', add_special_tokens=False).input_ids.cuda()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def tool_list(names, schemas):
    return [{"type": "function", "function": schemas[n]} for n in names]


def main():
    p = argparse.ArgumentParser(description='Score tool calling on three tests (see the docstring)')
    p.add_argument('--weight_path', default=os.path.join(ROOT, 'out', 'llm', 'toolsft_768.pth'), help='a native .pth checkpoint')
    p.add_argument('--label', default='', help='name for the output file; default = the weight file name')
    p.add_argument('--out_dir', default=os.path.join(ROOT, 'eval_out', 'llm'))
    p.add_argument('--limit_heldout', type=int, default=0, help='test 1: only the first N questions (0 = all 300)')
    a = p.parse_args()
    os.chdir(ROOT)

    import torch
    from transformers import AutoTokenizer
    from model.llm import DeuConfig, DeuForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))
    model = DeuForCausalLM(DeuConfig(hidden_size=768, num_hidden_layers=8))
    state = torch.load(a.weight_path, map_location='cpu')
    model.load_state_dict(state, strict=False)
    model = model.half().cuda().eval()
    label = a.label or os.path.splitext(os.path.basename(a.weight_path))[0]
    os.makedirs(a.out_dir, exist_ok=True)
    log = open(os.path.join(a.out_dir, f'toolcall_{label}.jsonl'), 'w', encoding='utf-8')

    results = {}

    # test 1: held-out generated questions, with the tools exactly as the training data offered them
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'dataset', 'llm', 'toolcall_en_eval.jsonl'), encoding='utf-8')]
    if a.limit_heldout: rows = rows[:a.limit_heldout]
    t1 = {'n': 0, 'format': 0, 'tool': 0, 'exact': 0}
    for r in rows:
        tools = json.loads(r['tools'])
        text = run(model, tokenizer, tools, r['question'])
        calls, fmt = parse_calls(text)
        fmt, tool_ok, exact_ok = judge(text, calls, r['expected_calls'])
        t1['n'] += 1; t1['format'] += fmt; t1['tool'] += tool_ok; t1['exact'] += exact_ok
        log.write(json.dumps({'test': 'heldout', 'question': r['question'], 'answer': text, 'calls': calls,
                              'expected': r['expected_calls'], 'exact': exact_ok}, ensure_ascii=False) + '\n')
    results['1 held-out'] = t1

    # test 2: paraphrases
    t2 = {'n': 0, 'format': 0, 'tool': 0, 'exact': 0}
    for q, names, want in PARAPHRASES:
        tools = tool_list(names, TOOL_SCHEMAS)
        text = run(model, tokenizer, tools, q)
        calls, fmt = parse_calls(text)
        fmt, tool_ok, exact_ok = judge(text, calls, want)
        t2['n'] += 1; t2['format'] += fmt; t2['tool'] += tool_ok; t2['exact'] += exact_ok
        log.write(json.dumps({'test': 'paraphrase', 'question': q, 'answer': text, 'calls': calls,
                              'expected': want, 'exact': exact_ok}, ensure_ascii=False) + '\n')
    results['2 paraphrase'] = t2

    # test 3: tools never seen in training (schemas given in the prompt)
    t3 = {'n': 0, 'format': 0, 'tool': 0, 'exact': 0, 'no_call_ok': 0, 'no_call_n': 0}
    for q, names, want in UNSEEN:
        tools = [{"type": "function", "function": UNSEEN_SCHEMAS[n]} for n in names]
        text = run(model, tokenizer, tools, q)
        calls, fmt = parse_calls(text)
        fmt, tool_ok, exact_ok = judge(text, calls, want)
        t3['n'] += 1; t3['format'] += fmt; t3['tool'] += tool_ok; t3['exact'] += exact_ok
        if not want: t3['no_call_n'] += 1; t3['no_call_ok'] += fmt
        log.write(json.dumps({'test': 'unseen', 'question': q, 'answer': text, 'calls': calls,
                              'expected': want, 'exact': exact_ok}, ensure_ascii=False) + '\n')
    results['3 unseen tools'] = t3
    log.close()

    print(f'\n== tool calling: {label}')
    print(f'{"test":<16}{"n":>5}{"format %":>10}{"tool %":>9}{"exact %":>9}')
    for name, r in results.items():
        pct = lambda k: f'{100 * r[k] / r["n"]:.0f}'
        print(f'{name:<16}{r["n"]:>5}{pct("format"):>10}{pct("tool"):>9}{pct("exact"):>9}')
    t3 = results['3 unseen tools']
    print(f'no-tool-fits questions answered without a call: {t3["no_call_ok"]}/{t3["no_call_n"]}')
    print(f'answers written to {os.path.join(a.out_dir, f"toolcall_{label}.jsonl")}')


if __name__ == '__main__':
    main()
