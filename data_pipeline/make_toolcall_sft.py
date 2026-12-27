"""Make English tool-calling SFT data: complete examples of the whole tool loop.

Why this exists
    The original DeuModels taught tool calling with ~77k Chinese examples inside sft_t2t_mini. Our English filter
    (prepare_english_data.py keeps only rows with no Chinese characters) dropped every one of them, so the English
    model has never seen a <tool_call>. This script writes new English examples to teach it.

What one example looks like (the chat template turns each message into text, see model/tokenizer_config.json):
    system  : the tool definitions (JSON), the template puts them in <tools>...</tools>
    user    : "What's the weather in London?"
    assistant: a <tool_call>{"name": ..., "arguments": {...}}</tool_call>      <- what we want the model to learn
    tool    : <tool_response>{"city": "London", ...}</tool_response>          <- the result of really running the tool
    assistant: "It is 5°C and light rain in London."                        <- the answer that uses the result

Only the assistant turns are trained on (SFTDataset.generate_labels), so the model learns to CALL tools and to
ANSWER from results, not to write the tool results itself.

Outputs (in dataset/llm/):
    toolcall_en.jsonl        training examples (one JSON per line, same format as sft_en.jsonl)
    toolcall_en_val.jsonl    held-out examples, the trainer reads this automatically as its validation set
    toolcall_en_eval.jsonl   the same held-out questions with the expected calls, for measure_toolcall.py

Usage (from llm/):
    python data_pipeline/make_toolcall_sft.py                    # 6000 train, 300 val
    python data_pipeline/make_toolcall_sft.py --n 12000
Every example is generated from fixed tables with known answers, so the expected call is always exact.
The tool schemas, mock tables and query wording come from prepare_english_data.py, and the mock results follow
trainer/train_agent.py, so these examples agree with the agentic RL stage.
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LLM = os.path.dirname(HERE)
sys.path.insert(0, LLM)
from prepare_english_data import (TOOL_SCHEMAS, WEATHER, TIMES, TZ_CITY, RATES, TRANSLATIONS, UNITS, fmt)  # noqa: E402

DS = os.path.join(LLM, 'dataset', 'llm')


# ---------------------------------------------------------------- one question per tool
# Each function returns (question, arguments, result, answer). `arguments` is exactly what the model must write inside
# <tool_call>; `result` is what the tool returns; `answer` is the final sentence that uses the result.

def q_math(rng):
    a, b, c = rng.randint(2, 999), rng.randint(2, 999), rng.randint(2, 40)
    kind = rng.randrange(5)
    if kind == 0: e = f'{a}+{b}'
    elif kind == 1: e = f'{a}-{b}'
    elif kind == 2: e = f'{a}*{b}'
    elif kind == 3: e = f'{a * c}/{c}'
    else: e = f'({a}+{b})*{c}'
    r = fmt(eval(e))  # the expression is built above from small integers, so eval is safe here
    ask = rng.choice(["What is {e}?", "Calculate {e}", "Compute {e} for me", "How much is {e}?", "Please work out {e}"])
    return ask.format(e=e), {"expression": e}, {"result": r}, f"{e} equals {r}."


def q_unit(rng):
    f, t, k = rng.choice(UNITS)
    v = rng.randint(1, 200)
    if f == 'celsius': r = v * 1.8 + 32
    elif f == 'fahrenheit': r = (v - 32) / 1.8
    else: r = v * k
    ask = rng.choice(["Convert {v} {f} to {t}", "How much is {v} {f} in {t}?", "Please convert {v} {f} into {t}"])
    return ask.format(v=v, f=f, t=t), {"value": v, "from_unit": f, "to_unit": t}, {"result": round(r, 4)}, \
        f"{v} {f} is {fmt(r)} {t}."


def q_weather(rng):
    city = rng.choice(list(WEATHER))
    temp, cond = WEATHER[city]
    ask = rng.choice(["What's the weather in {c}?", "How's the weather in {c} today?", "Check the weather in {c}",
                      "Tell me the current weather in {c}"])
    return ask.format(c=city), {"location": city}, \
        {"city": city, "temperature": temp, "humidity": "65%", "condition": cond}, \
        f"It is {temp} and {cond} in {city}."


def q_time(rng):
    tz = rng.choice(list(TIMES))
    ask = rng.choice(["What time is it in {c}?", "Tell me the current time in {c}", "What's the local time in {c}?"])
    return ask.format(c=TZ_CITY[tz]), {"timezone": tz}, {"datetime": TIMES[tz], "timezone": tz}, \
        f"In {TZ_CITY[tz]} it is {TIMES[tz]}."


def q_rate(rng):
    (f, t), r = rng.choice(list(RATES.items()))
    ask = rng.choice(["What's the exchange rate from {f} to {t}?", "How many {t} is one {f} worth?",
                      "Look up the {f}/{t} exchange rate"])
    return ask.format(f=f, t=t), {"from_currency": f, "to_currency": t}, {"from": f, "to": t, "rate": r}, \
        f"One {f} is worth {r} {t}."


def q_translate(rng):
    (txt, lang), r = rng.choice(list(TRANSLATIONS.items()))
    ask = rng.choice(["Translate '{x}' to {l}", "How do you say '{x}' in {l}?", "Please translate '{x}' into {l}"])
    return ask.format(x=txt, l=lang), {"text": txt, "target_language": lang}, {"translated_text": r}, \
        f"In {lang} it is: {r}"


QUESTIONS = {'calculate_math': q_math, 'unit_converter': q_unit, 'get_current_weather': q_weather,
             'get_current_time': q_time, 'get_exchange_rate': q_rate, 'translate_text': q_translate}
JOIN = [' Also, ', ' And ', ' Plus, ', ' Then ']


# ---------------------------------------------------------------- one conversation
def make_example(rng):
    """One user request that needs 1 or 2 tools. Returns (conversation, expected_calls)."""
    needed = rng.sample(list(QUESTIONS), rng.choice([1, 1, 1, 2]))  # mostly single calls, some two-tool requests
    questions = [QUESTIONS[n](rng) for n in needed]
    # The user message: the questions joined in one sentence (the second one starts lower-case, as in speech).
    parts = [questions[0][0]] + [q[0][0].lower() + q[0][1:] for q in questions[1:]]
    user = parts[0]
    for p in parts[1:]:
        user += rng.choice(JOIN) + p
    # The system message lists the tools needed plus up to 3 unrelated ones, in random order (as a real app would).
    extra = [n for n in TOOL_SCHEMAS if n not in needed]
    avail = list(dict.fromkeys(needed + rng.sample(extra, rng.randint(0, min(3, len(extra))))))
    rng.shuffle(avail)
    tools = [{"type": "function", "function": TOOL_SCHEMAS[n]} for n in avail]
    calls = [{"name": n, "arguments": q[1]} for n, q in zip(needed, questions)]
    conv = [{"role": "system", "content": "", "tools": json.dumps(tools, ensure_ascii=False)},
            {"role": "user", "content": user},
            {"role": "assistant", "content": "", "reasoning_content": "",
             "tool_calls": json.dumps(calls, ensure_ascii=False)}]
    for q in questions:  # one tool message per call, in the same order
        conv.append({"role": "tool", "content": json.dumps(q[2], ensure_ascii=False)})
    conv.append({"role": "assistant", "content": ' '.join(q[3] for q in questions), "reasoning_content": ""})
    return {"conversations": conv}, calls


def main():
    p = argparse.ArgumentParser(description="Write English tool-calling SFT data (see the docstring)")
    p.add_argument('--n', type=int, default=6000, help='training examples')
    p.add_argument('--n_val', type=int, default=300, help='held-out examples')
    p.add_argument('--seed', type=int, default=11)
    a = p.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(DS, exist_ok=True)
    seen, rows = set(), []
    # Make the val questions differ from the training questions (same user text = a leak that inflates the score).
    val_rows, eval_rows = [], []
    while len(rows) < a.n or len(val_rows) < a.n_val:
        ex, calls = make_example(rng)
        key = ex['conversations'][1]['content']
        if key in seen:
            continue
        seen.add(key)
        if len(val_rows) < a.n_val and rng.random() < 0.05:
            val_rows.append(ex)
            eval_rows.append({"question": key, "tools": ex['conversations'][0]['tools'], "expected_calls": calls})
        elif len(rows) < a.n:
            rows.append(ex)
    for name, data in [('toolcall_en.jsonl', rows), ('toolcall_en_val.jsonl', val_rows)]:
        with open(os.path.join(DS, name), 'w', encoding='utf-8') as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(DS, 'toolcall_en_eval.jsonl'), 'w', encoding='utf-8') as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'wrote {len(rows)} train, {len(val_rows)} val, {len(eval_rows)} eval questions to {DS}')


if __name__ == '__main__':
    main()
