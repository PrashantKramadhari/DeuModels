#!/usr/bin/env python3
"""Build English-only training data for deumodels, vision and omni.

Every output is written next to the original file with an `_en` suffix; the original (mostly Chinese) files are
never modified.
The originals live in ../zh_archive/<mode>/dataset/, outside the project (download_all.sh puts them there).
Run from anywhere; the datasets cache defaults to .hf_datasets_cache/ in the project:

    python prepare_english_data.py                      # every stage
    python prepare_english_data.py --stages sft,dpo     # only some stages

Stages and outputs
  pretrain  dataset/llm/pretrain_en.jsonl        FineWeb-Edu (sample-10BT), chunked     {"text"}
  sft       dataset/llm/sft_en.jsonl             smol-smoltalk + English rows of sft_t2t_mini
  dpo       dataset/llm/dpo_en.jsonl             UltraFeedback-binarized + English rows of dpo.jsonl
  rlaif     dataset/llm/rlaif_en.jsonl           English prompts (smoltalk + English rows of rlaif)
  agent     dataset/llm/agent_rl_en.jsonl, agent_rl_math_en.jsonl   generated, English tools
  lora      dataset/llm/lora_{identity,medical,exam}_en.jsonl
  val       dataset/llm/pretrain_en_val.jsonl, sft_en_val.jsonl   held-out rows (moved out of train)
  vlm       dataset/vision/sft_i2t_en.parquet, pretrain_i2t_en.parquet   English rows only
Omni sft_t2a / sft_a2a data is already 100 % English and needs no conversion.
"""
import argparse
import ast
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LLM_DS = os.path.join(ROOT, 'dataset', 'llm')
VLM_DS = os.path.join(ROOT, 'dataset', 'vision')
OMNI_DS = os.path.join(ROOT, 'dataset', 'omni')
ZH_ARCHIVE = os.path.join(os.path.dirname(ROOT), 'zh_archive')   # the original Chinese files, outside the project


def orig(ds_dir, name):
    """Path of an original (Chinese) source file: zh_archive/<project>/dataset/<name>, or <dataset>/<name> if not moved yet."""
    zh = os.path.join(ZH_ARCHIVE, os.path.basename(ds_dir), 'dataset', name)
    return zh if os.path.exists(zh) or not os.path.exists(os.path.join(ds_dir, name)) else os.path.join(ds_dir, name)


os.environ.setdefault('HF_DATASETS_CACHE', os.path.join(ROOT, '.hf_datasets_cache'))

# CJK ideographs, kana, hangul, CJK & fullwidth punctuation
CJK_CLASS = '[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]'  # literal chars (RE2-safe)
CJK_RE = re.compile(CJK_CLASS)


def has_cjk(obj):
    return CJK_RE.search(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)) is not None


def log(*a):
    print('[prepare_en]', *a, flush=True)


def write_jsonl(path, rows, shuffle=True, seed=42):
    rows = list(rows)
    if shuffle:
        random.Random(seed).shuffle(rows)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + '\n')
    os.replace(tmp, path)
    log(f'wrote {len(rows):,} rows -> {path} ({os.path.getsize(path) / 1e6:,.1f} MB)')


def english_rows(path):
    """Yield parsed rows of an original jsonl file that contain no CJK text at all."""
    if not os.path.exists(path):
        log(f'skip missing {path}')
        return
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip() and not CJK_RE.search(line):
                yield json.loads(line)


def stream(name, config=None, split='train', **kw):
    from datasets import load_dataset
    return load_dataset(name, config, split=split, streaming=True, **kw)


def as_list(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def clean_msgs(msgs):
    out = []
    for m in as_list(msgs):
        role, content = m.get('role'), (m.get('content') or '').strip()
        if role not in ('system', 'user', 'assistant') or (not content and role != 'system'):
            return None
        out.append({'role': role, 'content': content})
    if not out or out[-1]['role'] != 'assistant':
        return None
    return out


SMOL_BAD = re.compile(r'SmolLM|Hugging ?Face|HuggingFace', re.I)


def smoltalk(limit=None):
    """Clean English chat conversations from smol-smoltalk (assistant identity mentions dropped)."""
    n = 0
    for r in stream('HuggingFaceTB/smol-smoltalk'):
        msgs = clean_msgs(r['messages'])
        if not msgs or has_cjk(msgs) or SMOL_BAD.search(json.dumps(msgs)):
            continue
        yield msgs
        n += 1
        if limit and n >= limit:
            return


# ----------------------------------------------------------------------------------------------- pretrain
def chunk_text(text, max_chars, min_chars):
    paras = [p.strip() for p in re.split(r'\n\s*\n|\n', text) if p.strip()]
    buf = ''
    for p in paras:
        while len(p) > max_chars:  # split very long paragraphs at a sentence boundary
            cut = max(p.rfind('. ', 0, max_chars), p.rfind('? ', 0, max_chars), p.rfind('! ', 0, max_chars))
            cut = cut + 1 if cut > min_chars else max_chars
            head, p = p[:cut].strip(), p[cut:].strip()
            if buf:
                yield buf
                buf = ''
            yield head
        if len(buf) + len(p) + 1 > max_chars and buf:
            yield buf
            buf = ''
        buf = f'{buf}\n{p}' if buf else p
    if buf:
        yield buf


def stage_pretrain(a):
    out = os.path.join(LLM_DS, 'pretrain_en.jsonl')
    ds = stream('HuggingFaceFW/fineweb-edu', 'sample-10BT').shuffle(seed=42, buffer_size=20000)
    rows, size, docs = [], 0, 0
    for r in ds:
        if r.get('int_score', 3) < 3:  # keep the more educational half
            continue
        docs += 1
        for c in chunk_text(r['text'], a.chunk_chars, 200):
            if len(c) < 200 or has_cjk(c):   # English only: skip chunks with any Chinese/Japanese/Korean text
                continue
            line = json.dumps({'text': c}, ensure_ascii=False)
            rows.append(line)
            size += len(line.encode()) + 1
        if docs % 50000 == 0:
            log(f'pretrain: {docs:,} docs, {len(rows):,} chunks, {size / 1e9:.2f} GB')
        if size >= a.pretrain_gb * 1e9:
            break
    write_jsonl(out, rows)


# ----------------------------------------------------------------------------------------------- sft
def stage_sft(a):
    rows = [json.dumps({'conversations': m}, ensure_ascii=False) for m in smoltalk()
            if sum(len(x['content']) for x in m) <= a.sft_max_chars]
    log(f'sft: {len(rows):,} smoltalk conversations')
    kept = [json.dumps(r, ensure_ascii=False) for r in english_rows(orig(LLM_DS, 'sft_t2t_mini.jsonl'))]
    log(f'sft: {len(kept):,} English rows kept from sft_t2t_mini (incl. <think> / tool-call examples)')
    write_jsonl(os.path.join(LLM_DS, 'sft_en.jsonl'), rows + kept)


# ----------------------------------------------------------------------------------------------- dpo
def stage_dpo(a):
    rows = list(english_rows(orig(LLM_DS, 'dpo.jsonl')))
    log(f'dpo: {len(rows):,} English rows kept from dpo.jsonl')
    n = 0
    for r in stream('HuggingFaceH4/ultrafeedback_binarized', split='train_prefs'):
        if float(r['score_chosen']) <= float(r['score_rejected']):
            continue
        ch, rj = clean_msgs(r['chosen']), clean_msgs(r['rejected'])
        if not ch or not rj or has_cjk(ch) or has_cjk(rj):
            continue
        if max(sum(len(m['content']) for m in x) for x in (ch, rj)) > a.dpo_max_chars:
            continue
        rows.append({'chosen': ch, 'rejected': rj})
        n += 1
        if n >= a.dpo_n:
            break
    log(f'dpo: {n:,} UltraFeedback pairs')
    write_jsonl(os.path.join(LLM_DS, 'dpo_en.jsonl'), rows)


# ----------------------------------------------------------------------------------------------- rlaif
def prompt_from(msgs, rng, max_chars=1500):
    """Cut a conversation at a random assistant turn and blank it: RL prompt in the rlaif format."""
    idx = [i for i, m in enumerate(msgs) if m['role'] == 'assistant' and i > 0]
    for i in rng.sample(idx, len(idx)):
        ctx = [m for m in msgs[:i] if m['role'] != 'system']
        if ctx and ctx[0]['role'] == 'user' and sum(len(m['content']) for m in ctx) <= max_chars:
            return ctx + [{'role': 'assistant', 'content': ''}]
    return None


def stage_rlaif(a):
    rng = random.Random(1)
    rows = list(english_rows(orig(LLM_DS, 'rlaif.jsonl')))
    log(f'rlaif: {len(rows):,} English rows kept from rlaif.jsonl')
    for msgs in smoltalk():
        if len(rows) >= a.rlaif_n:
            break
        if rng.random() < 0.15:  # spread the sample over the whole dataset
            p = prompt_from(msgs, rng)
            if p:
                rows.append({'conversations': p})
    write_jsonl(os.path.join(LLM_DS, 'rlaif_en.jsonl'), rows)


# ----------------------------------------------------------------------------------------------- agent RL
# Tool schemas and mock tables must match trainer/train_agent.py (its mock data was switched to English).
TOOL_SCHEMAS = {
    'calculate_math': {"name": "calculate_math", "description": "Evaluate a math expression; supports + - * / and ** (power)",
                       "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "Math expression, e.g. 123+456 or 2**10"}}, "required": ["expression"]}},
    'unit_converter': {"name": "unit_converter", "description": "Convert a value between units (km/miles, kg/pounds, meters/feet, celsius/fahrenheit)",
                       "parameters": {"type": "object", "properties": {"value": {"type": "number", "description": "Value to convert"}, "from_unit": {"type": "string", "description": "Source unit, e.g. km"}, "to_unit": {"type": "string", "description": "Target unit, e.g. miles"}}, "required": ["value", "from_unit", "to_unit"]}},
    'get_current_weather': {"name": "get_current_weather", "description": "Get the current weather for a city",
                            "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name, e.g. London"}}, "required": ["location"]}},
    'get_current_time': {"name": "get_current_time", "description": "Get the current date and time in a timezone",
                         "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "description": "IANA timezone, e.g. Asia/Tokyo", "default": "Asia/Shanghai"}}, "required": []}},
    'get_exchange_rate': {"name": "get_exchange_rate", "description": "Get the exchange rate between two currencies",
                          "parameters": {"type": "object", "properties": {"from_currency": {"type": "string", "description": "Source currency code, e.g. USD"}, "to_currency": {"type": "string", "description": "Target currency code, e.g. EUR"}}, "required": ["from_currency", "to_currency"]}},
    'translate_text': {"name": "translate_text", "description": "Translate text into a target language",
                       "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "Text to translate"}, "target_language": {"type": "string", "description": "Target language, e.g. french"}}, "required": ["text", "target_language"]}},
}
WEATHER = {"Tokyo": ("12°C", "sunny"), "New York": ("8°C", "cloudy"), "London": ("5°C", "light rain"), "Paris": ("10°C", "overcast"),
           "Sydney": ("25°C", "clear"), "Berlin": ("7°C", "cloudy"), "Toronto": ("-2°C", "snow"), "Mumbai": ("31°C", "humid"),
           "Singapore": ("29°C", "thunderstorms"), "Beijing": ("28°C", "sunny"), "Shanghai": ("15°C", "cloudy"), "Dubai": ("35°C", "sunny")}
TIMES = {"Asia/Shanghai": "2025-03-07 14:30:00", "America/New_York": "2025-03-07 01:30:00", "Europe/London": "2025-03-07 06:30:00",
         "Asia/Tokyo": "2025-03-07 15:30:00", "Europe/Paris": "2025-03-07 07:30:00", "Australia/Sydney": "2025-03-07 17:30:00"}
TZ_CITY = {"America/New_York": "New York", "Europe/London": "London", "Asia/Tokyo": "Tokyo", "Europe/Paris": "Paris",
           "Australia/Sydney": "Sydney", "Asia/Shanghai": "Shanghai"}
RATES = {("USD", "CNY"): 7.21, ("EUR", "CNY"): 7.85, ("GBP", "CNY"): 9.12, ("JPY", "CNY"): 0.048, ("USD", "EUR"): 0.92,
         ("USD", "GBP"): 0.79, ("CNY", "JPY"): 20.83, ("AUD", "CNY"): 4.72}
TRANSLATIONS = {("Good morning", "french"): "Bonjour", ("Thank you very much", "spanish"): "Muchas gracias",
                ("Hello World", "german"): "Hallo Welt", ("I love programming", "french"): "J'aime programmer",
                ("Happy birthday", "spanish"): "Feliz cumpleaños", ("The weather is nice today", "german"): "Das Wetter ist heute schön",
                ("Good night", "french"): "Bonne nuit", ("See you tomorrow", "spanish"): "Hasta mañana",
                ("Machine learning is interesting", "german"): "Maschinelles Lernen ist interessant", ("Where is the library?", "french"): "Où est la bibliothèque ?"}
UNITS = [("km", "miles", 0.621371), ("miles", "km", 1.60934), ("kg", "pounds", 2.20462), ("pounds", "kg", 0.453592),
         ("meters", "feet", 3.28084), ("feet", "meters", 0.3048), ("celsius", "fahrenheit", None), ("fahrenheit", "celsius", None)]


def fmt(x):
    x = round(x, 4)
    return str(int(x)) if float(x).is_integer() else str(x)


def math_query(rng):
    a, b, c = rng.randint(2, 9999), rng.randint(2, 9999), rng.randint(2, 40)
    kind = rng.randrange(7)
    if kind == 0: e = f'{a}+{b}'
    elif kind == 1: e = f'{a}-{b}'
    elif kind == 2: e = f'{a}*{b}'
    elif kind == 3: q = rng.randint(2, 999); e = f'{q * c}/{c}'
    elif kind == 4: e = f'{rng.randint(2, 99)}**2'
    elif kind == 5: e = f'{a % 1000}+{b % 1000}*{c}'
    else: e = f'({a % 1000}+{b % 1000})*{c}'
    gt = fmt(eval(e))  # trusted, generated above
    t = rng.choice(["What is {e}?", "Calculate {e}", "Compute {e} for me", "Can you work out {e}?", "How much is {e}?",
                    "Please calculate {e}", "Help me figure out {e}", "What does {e} equal?"])
    return t.format(e=e), gt


def unit_query(rng):
    f, t, k = rng.choice(UNITS)
    v = rng.randint(1, 200)
    if f == 'celsius': r = v * 1.8 + 32
    elif f == 'fahrenheit': r = (v - 32) / 1.8
    else: r = v * k
    q = rng.choice(["Convert {v} {f} to {t}", "How much is {v} {f} in {t}?", "What is {v} {f} in {t}?", "Please convert {v} {f} into {t}"])
    return q.format(v=v, f=f, t=t), fmt(r)


def weather_query(rng):
    city = rng.choice(list(WEATHER))
    q = rng.choice(["What's the weather in {c}?", "How's the weather in {c} today?", "Check the weather in {c}",
                    "Is it cold in {c} right now?", "Tell me the current weather in {c}"])
    return q.format(c=city), list(WEATHER[city])


def time_query(rng):
    tz = rng.choice(list(TIMES))
    if tz == 'Asia/Shanghai' and rng.random() < 0.5:
        return rng.choice(["What time is it now?", "Tell me the current time", "What's the date and time right now?"]), TIMES[tz]
    q = rng.choice(["What time is it in {c}?", "Tell me the current time in {c}", "What's the local time in {c} ({tz})?",
                    "Check the time for timezone {tz}"])
    return q.format(c=TZ_CITY[tz], tz=tz), TIMES[tz]


def rate_query(rng):
    (f, t), r = rng.choice(list(RATES.items()))
    q = rng.choice(["What's the exchange rate from {f} to {t}?", "Check {f} to {t} rate", "How many {t} is one {f} worth?",
                    "Look up the {f}/{t} exchange rate"])
    return q.format(f=f, t=t), str(r)


def translate_query(rng):
    (txt, lang), r = rng.choice(list(TRANSLATIONS.items()))
    q = rng.choice(["Translate '{x}' to {l}", "How do you say '{x}' in {l}?", "Please translate '{x}' into {l}",
                    "What is '{x}' in {l}?"])
    return q.format(x=txt, l=lang), r


QUERIES = {'calculate_math': math_query, 'unit_converter': unit_query, 'get_current_weather': weather_query,
           'get_current_time': time_query, 'get_exchange_rate': rate_query, 'translate_text': translate_query}
JOIN = ['. Also, ', '. And ', '. Additionally, ', '. Plus, ', ', and also ', '. Then ']


def lower_first(s):
    return s[0].lower() + s[1:] if s[:2] != "I " else s


def tool_sample(rng, needed, chat_pool, math_only=False):
    names = list(TOOL_SCHEMAS)
    extra = [n for n in names if n not in needed]
    avail = list(dict.fromkeys(needed + rng.sample(extra, rng.randint(0, min(3, len(extra))))))
    rng.shuffle(avail)
    tools = [{"type": "function", "function": TOOL_SCHEMAS[n]} for n in avail]
    parts, gt = [], []
    for i, n in enumerate(needed):
        q, g = QUERIES[n](rng)
        parts.append(q if i == 0 else lower_first(q))
        gt += g if isinstance(g, list) else [g]
    query = parts[0]
    for p in parts[1:]:
        sep = rng.choice(JOIN)
        query += (sep[1:] if query.endswith('?') and sep.startswith('.') else sep) + p
    conv = [{"role": "system", "content": "", "tools": json.dumps(tools, ensure_ascii=False)}]
    if chat_pool and not math_only and rng.random() < 0.45:  # some multi-turn context before the tool request
        ctx = rng.choice(chat_pool)
        conv += [{"role": m['role'], "content": m['content'], "reasoning_content": ""} for m in ctx]
    conv += [{"role": "user", "content": query}, {"role": "assistant", "content": ""}]
    return {"conversations": conv, "gt": gt}


def stage_agent(a):
    rng = random.Random(7)
    chat_pool, plain = [], []
    for msgs in smoltalk(limit=60000):
        msgs = [m for m in msgs if m['role'] != 'system']
        if not msgs or msgs[0]['role'] != 'user':
            continue
        if len(msgs) == 2 and sum(len(m['content']) for m in msgs) < 1500 and len(chat_pool) < 8000:
            chat_pool.append(msgs)
        else:
            p = prompt_from(msgs, rng)
            if p:
                plain.append({"conversations": p, "gt": []})
    # agent_rl: about half tool requests (1-3 calls, any tools) and half ordinary prompts without tools
    n_tool = a.agent_n // 2
    rows = [tool_sample(rng, rng.sample(list(TOOL_SCHEMAS), rng.choice([1, 1, 2, 2, 3])), chat_pool) for _ in range(n_tool)]
    rows += plain[:a.agent_n - n_tool]
    write_jsonl(os.path.join(LLM_DS, 'agent_rl_en.jsonl'), rows)
    rows = [tool_sample(rng, ['calculate_math'] * rng.choice([1, 2, 3]), None, math_only=True) for _ in range(a.agent_math_n)]
    write_jsonl(os.path.join(LLM_DS, 'agent_rl_math_en.jsonl'), rows)


# ----------------------------------------------------------------------------------------------- lora
IDENTITY_Q = ["hi", "hello", "Hello!", "Hey there", "Who are you?", "What is your name?", "What's your name?", "Introduce yourself.",
              "Can you introduce yourself?", "Tell me about yourself.", "Who created you?", "Who made you?", "Who developed you?",
              "Who is your developer?", "Which company built you?", "Are you ChatGPT?", "Are you GPT-4?", "Are you Claude?",
              "Are you made by OpenAI?", "Are you a human?", "Are you a real person?", "What are you?", "What kind of AI are you?",
              "What model are you?", "What can you do?", "How can you help me?", "Is DeuModels your name?", "What does DeuModels mean?",
              "How big are you?", "How many parameters do you have?", "Do you have feelings?", "Where do you come from?",
              "Are you open source?", "What language model is behind you?", "Who trained you?", "What should I call you?"]
IDENTITY_A = {
    'greet': ["Hello! I am DeuModels, an AI assistant developed by Jingyao Gong. How can I assist you today?",
              "Hi there! I'm DeuModels, a small AI assistant created by Jingyao Gong. What can I do for you?",
              "Hello! I'm DeuModels. Feel free to ask me anything."],
    'who': ["I am DeuModels, a lightweight AI assistant developed by Jingyao Gong.",
            "My name is DeuModels. I'm a small language model built by Jingyao Gong to help answer questions and chat.",
            "I'm DeuModels, an open-source, compact AI assistant created by Jingyao Gong."],
    'dev': ["I was developed by Jingyao Gong as part of the open-source DeuModels project.",
            "Jingyao Gong created me. I'm DeuModels, a small language model trained from scratch.",
            "I'm DeuModels, and my developer is Jingyao Gong."],
    'not': ["No, I'm not. I am DeuModels, a small AI assistant developed by Jingyao Gong.",
            "No. I'm DeuModels, an independent open-source model created by Jingyao Gong, not a product of another company."],
    'human': ["No, I'm not a human. I'm DeuModels, an AI language model developed by Jingyao Gong.",
              "I'm an AI, not a person. My name is DeuModels and I was created by Jingyao Gong."],
    'can': ["I'm DeuModels. I can answer questions, explain ideas, help with writing, do simple math and chat with you. As a small model I can make mistakes, so please double-check important facts.",
            "As DeuModels, I can help with questions, summaries, brainstorming, simple reasoning and everyday conversation."],
    'size': ["I'm DeuModels, a very small language model with only tens of millions of parameters, designed to be trained quickly on a single consumer GPU.",
             "DeuModels is tiny compared to large models: just tens of millions of parameters, which makes me fast and cheap to train."],
    'feel': ["I'm DeuModels, an AI language model, so I don't have feelings, but I'm happy to help you.",
             "As an AI, I don't experience feelings. I'm DeuModels, here to help with your questions."],
    'open': ["Yes. I'm DeuModels, and the DeuModels project by Jingyao Gong is open source, so anyone can study and train a model like me.",
             "Yes, DeuModels is an open-source project by Jingyao Gong."],
    'name': ["You can call me DeuModels. I'm an AI assistant developed by Jingyao Gong.", "DeuModels is the name! How can I help?"],
}
IDENTITY_MAP = {0: 'greet', 1: 'greet', 2: 'greet', 3: 'greet', 4: 'who', 5: 'name', 6: 'name', 7: 'who', 8: 'who', 9: 'who',
                10: 'dev', 11: 'dev', 12: 'dev', 13: 'dev', 14: 'dev', 15: 'not', 16: 'not', 17: 'not', 18: 'not', 19: 'human',
                20: 'human', 21: 'who', 22: 'who', 23: 'who', 24: 'can', 25: 'can', 26: 'name', 27: 'who', 28: 'size', 29: 'size',
                30: 'feel', 31: 'dev', 32: 'open', 33: 'who', 34: 'dev', 35: 'name'}


def stage_lora(a):
    rows = list(english_rows(orig(LLM_DS, 'lora_identity.jsonl')))
    for i, q in enumerate(IDENTITY_Q):
        for ans in IDENTITY_A[IDENTITY_MAP[i]][:3]:
            rows.append({"conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]})
    write_jsonl(os.path.join(LLM_DS, 'lora_identity_en.jsonl'), rows)

    rows = []
    for name in ('medalpaca/medical_meadow_wikidoc', 'medalpaca/medical_meadow_wikidoc_patient_information'):
        for r in stream(name):
            q, ans = (r.get('input') or '').strip(), (r.get('output') or '').strip()
            if len(q) > 5 and 20 < len(ans) <= 3000 and not has_cjk(q + ans):
                rows.append({"conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]})
    write_jsonl(os.path.join(LLM_DS, 'lora_medical_en.jsonl'), rows)

    rows = list(english_rows(orig(LLM_DS, 'lora_exam.jsonl')))
    log(f'lora_exam: {len(rows):,} English rows kept')
    n = 0
    for r in stream('cais/mmlu', 'auxiliary_train'):
        r = r.get('train', r)
        r = as_list(r) if isinstance(r, str) else r
        ch = r['choices']
        if len(ch) != 4 or len(r['question']) > 1500 or has_cjk(r):
            continue
        q = "Please select the correct option from A, B, C, D.\n\n" + r['question'].strip() + '\n' + \
            '\n'.join(f'{l}. {c}' for l, c in zip('ABCD', ch)) + '\nAnswer is'
        rows.append({"conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": 'ABCD'[int(r['answer'])]}]})
        n += 1
        if n >= a.exam_n:
            break
    write_jsonl(os.path.join(LLM_DS, 'lora_exam_en.jsonl'), rows)


# ----------------------------------------------------------------------------------------------- vlm
def filter_parquet(src, dst):
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    f = pq.ParquetFile(src)
    tmp, kept, total = dst + '.tmp', 0, 0
    writer = pq.ParquetWriter(tmp, f.schema_arrow, compression='zstd')
    for g in range(f.num_row_groups):
        t = f.read_row_group(g)
        mask = pc.invert(pc.match_substring_regex(t.column('conversations'), CJK_CLASS))
        t = t.filter(mask)
        total += f.metadata.row_group(g).num_rows
        kept += t.num_rows
        if t.num_rows:
            writer.write_table(t)
        if g % 50 == 0:
            log(f'{os.path.basename(src)}: row group {g}/{f.num_row_groups}, kept {kept:,}/{total:,}')
    writer.close()
    os.replace(tmp, dst)
    log(f'wrote {kept:,}/{total:,} English rows -> {dst} ({os.path.getsize(dst) / 1e9:.2f} GB)')


def stage_vlm(a):
    src = orig(VLM_DS, 'sft_i2t.parquet')
    dst = os.path.join(VLM_DS, 'sft_i2t_en.parquet')
    filter_parquet(src, dst)

    pre = orig(VLM_DS, 'pretrain_i2t.parquet')
    if not os.path.exists(pre):
        os.makedirs(os.path.dirname(pre), exist_ok=True)
        from huggingface_hub import hf_hub_download
        log('downloading pretrain_i2t.parquet (4.3 GB) ...')
        # the original author's HuggingFace repository (real name, keep it)
        hf_hub_download('jingyaogong/minimind-v_dataset', 'pretrain_i2t.parquet', repo_type='dataset', local_dir=os.path.dirname(pre))
    filter_parquet(pre, os.path.join(VLM_DS, 'pretrain_i2t_en.parquet'))


# ----------------------------------------------------------------------------------------------- val
def split_val(train, n):
    """Move the last n rows of an (already shuffled) jsonl file into <name>_val.jsonl. Runs again only if the
    train file was rebuilt after the last split, so re-running never eats more training rows."""
    val = train[:-len('.jsonl')] + '_val.jsonl'
    if not os.path.exists(train):
        log(f'skip missing {train}')
        return
    if os.path.exists(val) and os.path.getmtime(val) >= os.path.getmtime(train):
        log(f'{os.path.basename(val)} already split off, skipping')
        return
    with open(train, 'rb') as f:
        total = sum(1 for _ in f)
    if total <= 2 * n:
        log(f'{os.path.basename(train)} has only {total:,} rows, not splitting {n:,} off')
        return
    keep = total - n
    tmp = train + '.tmp'
    with open(train, 'rb') as f, open(tmp, 'wb') as t:
        for i, line in enumerate(f):
            if i == keep:
                break
            t.write(line)
        rest = [line] + list(f)
    with open(val, 'wb') as v:  # written after tmp, so val is newer than the train file it was split from
        v.writelines(rest)
    os.replace(tmp, train)
    log(f'split {len(rest):,} rows -> {val}; {keep:,} rows left in {os.path.basename(train)}')


def split_val_parquet(train, n, seed=42):
    """Parquet version of split_val. Parquet files are not necessarily shuffled (rows may be grouped by source), so
    n rows are picked at RANDOM positions instead of taking the last n. Streams one row group at a time, so a 4 GB
    image file never has to fit in memory. Same rule as split_val: runs again only if the train file is newer."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    val = train[:-len('.parquet')] + '_val.parquet'
    if not os.path.exists(train):
        log(f'skip missing {train}')
        return
    if os.path.exists(val) and os.path.getmtime(val) >= os.path.getmtime(train):
        log(f'{os.path.basename(val)} already split off, skipping')
        return
    f = pq.ParquetFile(train)
    total = f.metadata.num_rows
    if total <= 2 * n:
        log(f'{os.path.basename(train)} has only {total:,} rows, not splitting {n:,} off')
        return
    picked = set(random.Random(seed).sample(range(total), n))
    tmp = train + '.tmp'
    tw = pq.ParquetWriter(tmp, f.schema_arrow, compression='zstd')
    val_parts, start = [], 0
    for g in range(f.num_row_groups):
        t = f.read_row_group(g)
        mask = pa.array([start + i in picked for i in range(t.num_rows)])
        start += t.num_rows
        val_parts.append(t.filter(mask))
        rest = t.filter(pa.compute.invert(mask))
        if rest.num_rows:
            tw.write_table(rest)
    tw.close()
    pq.write_table(pa.concat_tables(val_parts), val, compression='zstd')  # written after tmp: val is newer
    os.replace(tmp, train)
    log(f'split {n:,} random rows -> {val}; {total - n:,} rows left in {os.path.basename(train)}')


def stage_val(a):
    # text model: the files are shuffled when they are written, so the last n rows are a random sample
    split_val(os.path.join(LLM_DS, 'pretrain_en.jsonl'), a.val_pretrain_n)
    split_val(os.path.join(LLM_DS, 'sft_en.jsonl'), a.val_sft_n)
    split_val(os.path.join(LLM_DS, 'dpo_en.jsonl'), a.val_dpo_n)
    split_val(os.path.join(LLM_DS, 'lora_medical_en.jsonl'), a.val_lora_n)
    split_val(os.path.join(LLM_DS, 'lora_exam_en.jsonl'), a.val_lora_n)
    # vision model
    split_val_parquet(os.path.join(VLM_DS, 'pretrain_i2t_en.parquet'), a.val_vlm_n)
    split_val_parquet(os.path.join(VLM_DS, 'sft_i2t_en.parquet'), a.val_vlm_n)
    # omni model (speech)
    split_val_parquet(os.path.join(OMNI_DS, 'sft_t2a_mini.parquet'), a.val_omni_n)
    split_val_parquet(os.path.join(OMNI_DS, 'sft_a2a_mini.parquet'), a.val_omni_n)


STAGES = {'pretrain': stage_pretrain, 'sft': stage_sft, 'dpo': stage_dpo, 'rlaif': stage_rlaif, 'agent': stage_agent,
          'lora': stage_lora, 'vlm': stage_vlm, 'val': stage_val}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stages', default='all', help=f'comma list of {",".join(STAGES)} or all')
    p.add_argument('--pretrain_gb', type=float, default=1.2, help='size of pretrain_en.jsonl (original mini: 1.2 GB)')
    p.add_argument('--chunk_chars', type=int, default=1200, help='max characters per pretrain sample')
    p.add_argument('--sft_max_chars', type=int, default=6000)
    p.add_argument('--dpo_n', type=int, default=30000)
    p.add_argument('--dpo_max_chars', type=int, default=3000)
    p.add_argument('--rlaif_n', type=int, default=20000)
    p.add_argument('--agent_n', type=int, default=40000)
    p.add_argument('--agent_math_n', type=int, default=20000)
    p.add_argument('--exam_n', type=int, default=30000)
    p.add_argument('--val_pretrain_n', type=int, default=5000, help='rows held out of pretrain_en for validation')
    p.add_argument('--val_sft_n', type=int, default=2000, help='rows held out of sft_en for validation')
    p.add_argument('--val_dpo_n', type=int, default=1000, help='pairs held out of dpo_en for validation')
    p.add_argument('--val_lora_n', type=int, default=500, help='rows held out of lora_medical_en / lora_exam_en')
    p.add_argument('--val_vlm_n', type=int, default=2000, help='rows held out of each vision parquet')
    p.add_argument('--val_omni_n', type=int, default=500, help='rows held out of each omni parquet')
    a = p.parse_args()
    todo = list(STAGES) if a.stages == 'all' else a.stages.split(',')
    for s in todo:
        if s not in STAGES:
            sys.exit(f'unknown stage {s}')
    for s in todo:
        log(f'=== stage {s} ===')
        STAGES[s](a)
    log('done')
