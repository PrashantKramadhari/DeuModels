"""Train the English tokenizer shared by deumodels, vision and omni.

    python trainer/llm/train_tokenizer_en.py              # train into model_en_tokenizer/, check it, print stats
    python trainer/llm/train_tokenizer_en.py --install    # ... and copy it into model/ (shared by all 3 modes)

==================================================================================================================
What a tokenizer is: a model never sees letters. The tokenizer cuts text into pieces ("tokens") from a fixed list of
VOCAB_SIZE entries and gives the model their numbers (ids); the model's output ids are turned back into text by the
same tokenizer. A model only works with the tokenizer it was trained with.

How it is trained here: byte-level BPE (byte-pair encoding), the scheme GPT-2 / Llama 3 / Qwen use.
  1. The first entries are the 36 special tokens (fixed ids 0-35), then the 256 possible byte values, so ANY text
     (other languages, emoji, code) can always be written, if necessary byte by byte.
  2. Count every pair of neighbouring tokens in the training text and merge the most frequent pair into a new token.
  3. Repeat until the vocabulary has VOCAB_SIZE entries. Frequent English words become single tokens (' house'),
     rare words are spelled from pieces (' mit' 'och' 'ond' 'ria').
Training starts from nothing: no merge is taken from the original Chinese-heavy tokenizer (now in zh_archive/<project>/model/).

What must NOT change, because model code depends on it (check() verifies all of it):
  * VOCAB_SIZE = 6400 (DeuConfig.vocab_size: the size of the embedding and output layers)
  * the id of every special token: <|im_start|> = 1 (BOS), <|im_end|> = 2 (EOS), <|image_pad|> = 12, ...
  * the chat template that turns a list of messages into the training text

Outputs (the two files transformers' AutoTokenizer.from_pretrained() reads):
  tokenizer.json          the vocabulary, the merges, and how text is pre-split and decoded
  tokenizer_config.json   which token is BOS / EOS / PAD, the special tokens, and the chat template
The original (Chinese data) version of this script is zh_archive/trainer/llm/train_tokenizer.py.
==================================================================================================================
"""
import os
import json
import shutil
import argparse
from tokenizers import decoders, models, pre_tokenizers, trainers, Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
LLM = os.path.abspath(os.path.join(HERE, '..', '..'))       # the project root (DeuModels/)
DS = os.path.join(LLM, 'dataset', 'llm')                     # the English LLM data
MODEL = os.path.join(LLM, 'model')                           # where the installed tokenizer lives (shared by all modes)
OUT = os.path.join(LLM, 'model_en_tokenizer')                # build folder; removed again after --install
ZH_ARCHIVE = os.path.join(LLM, '..', 'zh_archive', 'llm')     # the original Chinese LLM files, kept outside the project
FILES = ['tokenizer.json', 'tokenizer_config.json']

VOCAB_SIZE = 6400          # total entries including the special tokens; must equal DeuConfig.vocab_size
SPECIAL_TOKENS_NUM = 36    # ids 0-35 are reserved for special tokens

# Special tokens, in id order. <|endoftext|> = 0 is used for padding (and unknown), <|im_start|> = 1 starts every
# message (BOS), <|im_end|> = 2 ends it (EOS: generation stops here). The vision / audio markers are placeholders the
# vision and omni models replace with image / audio vectors (<|image_pad|> = 12, <|audio_pad|> = 16).
SPECIAL_TOKENS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
    "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"
]
# Tool-use and reasoning tags (ids 21-26). They are never split either, but they are NOT 'special': they must stay
# visible when text is decoded with skip_special_tokens=True, because the model's output has to contain them.
ADDITIONAL_TOKENS = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"]
# Spare slots (<|buffer1|> ... <|buffer9|>, ids 27-35) so a new special token can be added later without moving ids.
BUFFER_TOKENS = [f"<|buffer{i}|>" for i in range(1, SPECIAL_TOKENS_NUM - len(SPECIAL_TOKENS + ADDITIONAL_TOKENS) + 1)]
ALL_SPECIAL = SPECIAL_TOKENS + ADDITIONAL_TOKENS + BUFFER_TOKENS

# Jinja template used by tokenizer.apply_chat_template(). It writes every message as
# '<|im_start|>{role}\n{content}<|im_end|>\n', adds tool definitions to the system message, wraps tool calls in
# <tool_call>...</tool_call>, tool results in <tool_response>...</tool_response>, and reasoning in <think>...</think>.
# add_generation_prompt=True ends the text with '<|im_start|>assistant\n' (the model's turn); open_thinking controls
# whether an empty <think> block is pre-filled. Identical to the original DeuModels template.
CHAT_TEMPLATE = '{%- if tools %}\n    {{- \'<|im_start|>system\\n\' }}\n    {%- if messages[0].role == \'system\' %}\n        {{- messages[0].content + \'\\n\\n\' }}\n    {%- endif %}\n    {{- "# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}\n    {%- for tool in tools %}\n        {{- "\\n" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}\\n</tool_call><|im_end|>\\n" }}\n{%- else %}\n    {%- if messages[0].role == \'system\' %}\n        {{- \'<|im_start|>system\\n\' + messages[0].content + \'<|im_end|>\\n\' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith(\'<tool_response>\') and message.content.endswith(\'</tool_response>\')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if message.content is string %}\n        {%- set content = message.content %}\n    {%- else %}\n        {%- set content = \'\' %}\n    {%- endif %}\n    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}\n        {{- \'<|im_start|>\' + message.role + \'\\n\' + content + \'<|im_end|>\' + \'\\n\' }}\n    {%- elif message.role == "assistant" %}\n        {%- set reasoning_content = \'\' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if \'</think>\' in content %}\n                {%- set reasoning_content = content.split(\'</think>\')[0].rstrip(\'\\n\').split(\'<think>\')[-1].lstrip(\'\\n\') %}\n                {%- set content = content.split(\'</think>\')[-1].lstrip(\'\\n\') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if true %}\n            {{- \'<|im_start|>\' + message.role + \'\\n<think>\\n\' + reasoning_content.strip(\'\\n\') + \'\\n</think>\\n\\n\' + content.lstrip(\'\\n\') }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- \'\\n\' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- \'<tool_call>\\n{"name": "\' }}\n                {{- tool_call.name }}\n                {{- \'", "arguments": \' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- \'}\\n</tool_call>\' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- \'<|im_end|>\\n\' }}\n    {%- elif message.role == "tool" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}\n            {{- \'<|im_start|>user\' }}\n        {%- endif %}\n        {{- \'\\n<tool_response>\\n\' }}\n        {{- content }}\n        {{- \'\\n</tool_response>\' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}\n            {{- \'<|im_end|>\\n\' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- \'<|im_start|>assistant\\n\' }}\n    {%- if open_thinking is defined and open_thinking is true %}\n        {{- \'<think>\\n\' }}\n    {%- else %}\n        {{- \'<think>\\n\\n</think>\\n\\n\' }}\n    {%- endif %}\n{%- endif %}'


def english_texts(n_pretrain, n_sft):
    """Yield the training text: the first n_pretrain rows of pretrain_en.jsonl (web articles) and the first n_sft
    conversations of sft_en.jsonl. Both files were shuffled when they were built, so 'first N' is a random sample.
    The *_val.jsonl files are never read. Chat rows contribute everything the model will ever see written: message
    text, reasoning, tool calls and tool definitions (JSON), so the vocabulary also covers code and JSON syntax."""
    with open(os.path.join(DS, 'pretrain_en.jsonl'), encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= n_pretrain:
                break
            yield json.loads(line)['text']
    with open(os.path.join(DS, 'sft_en.jsonl'), encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= n_sft:
                break
            msgs = json.loads(line)['conversations']
            yield '\n'.join(str(m.get(k)) for m in msgs for k in ('content', 'reasoning_content', 'tool_calls', 'tools') if m.get(k))


def train_tokenizer(texts, out_dir):
    """Learn a byte-level BPE vocabulary from `texts` and write tokenizer.json + tokenizer_config.json to out_dir."""
    tokenizer = Tokenizer(models.BPE())
    # ByteLevel pre-tokenizer: split text into words first (a leading space stays attached: ' house') and map every
    # byte to a printable stand-in character. Merges never cross these word boundaries.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    # The trainer puts ALL_SPECIAL at ids 0-35, seeds the vocabulary with the 256 byte characters (initial_alphabet),
    # then keeps merging the most frequent neighbouring pair until VOCAB_SIZE entries exist.
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, show_progress=True,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=ALL_SPECIAL)
    tokenizer.train_from_iterator(texts, trainer=trainer)   # streams the texts: the data never has to fit in RAM
    tokenizer.decoder = decoders.ByteLevel()                # stand-in characters -> original UTF-8 text
    tokenizer.add_special_tokens(SPECIAL_TOKENS)            # never split them; may be skipped when decoding

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'tokenizer.json')
    tokenizer.save(path)
    # The trainer registered every reserved token as 'special'; flip the tool / think tags and buffers back to normal
    # so they stay visible in decoded text.
    data = json.load(open(path, encoding='utf-8'))
    for t in data['added_tokens']:
        t['special'] = t['content'] in SPECIAL_TOKENS
    json.dump(data, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    # tokenizer_config.json: tells transformers which token plays which role and how to render a chat.
    added_tokens_decoder = {str(tokenizer.token_to_id(t)): {
        "content": t, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False,
        "special": t in SPECIAL_TOKENS} for t in ALL_SPECIAL}
    config = {
        "add_bos_token": False,            # the chat template writes <|im_start|> itself
        "add_eos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens_decoder,
        "additional_special_tokens": [t for t in SPECIAL_TOKENS if t != "<|endoftext|>"],
        "bos_token": "<|im_start|>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",         # generation stops when the model writes this
        "legacy": True,
        "model_max_length": 131072,
        "pad_token": "<|endoftext|>",      # id 0; datasets give padding positions label -100
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "unk_token": "<|endoftext|>",      # never actually needed: byte-level BPE can write any text
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
        "chat_template": CHAT_TEMPLATE,
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    json.dump(config, open(os.path.join(out_dir, 'tokenizer_config.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=4)


def check(tok_dir, ref_dir):
    """Compatibility test against the original tokenizer in zh_archive/model/: same size, the same id for each of the 36
    special tokens, the same BOS/EOS/PAD, identical chat-template output, and decode(encode(text)) == text (emoji
    included). If any of these failed, code that relies on fixed ids (e.g. <|image_pad|> = 12) would silently break."""
    from transformers import AutoTokenizer
    new, ref = AutoTokenizer.from_pretrained(tok_dir), AutoTokenizer.from_pretrained(ref_dir)
    assert len(new) == len(ref) == VOCAB_SIZE, (len(new), len(ref))
    for t in json.load(open(os.path.join(ref_dir, 'tokenizer.json'), encoding='utf-8'))['added_tokens']:
        assert new.convert_tokens_to_ids(t['content']) == t['id'], t
    assert (new.bos_token_id, new.eos_token_id, new.pad_token_id) == (ref.bos_token_id, ref.eos_token_id, ref.pad_token_id)
    msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Where are you from?"},
            {"role": "assistant", "content": "I come from the moon. 🌙"}]
    prompt = new.apply_chat_template(msgs, tokenize=False)
    assert prompt == ref.apply_chat_template(msgs, tokenize=False)
    assert new.decode(new(prompt).input_ids) == prompt
    print(f'check ok: {SPECIAL_TOKENS_NUM} special tokens keep their ids, chat template identical, decode is lossless')


def stats(tok_dir, ref_dir=None):
    """Characters per token on the held-out validation files (higher = shorter sequences for the same text), the
    share of samples longer than the trainers' default max_seq_len, and one sentence cut into its tokens."""
    from transformers import AutoTokenizer
    toks = {'new': AutoTokenizer.from_pretrained(tok_dir)}
    if ref_dir:
        toks['original'] = AutoTokenizer.from_pretrained(ref_dir)
    pre = [json.loads(l)['text'] for l in open(os.path.join(DS, 'pretrain_en_val.jsonl'), encoding='utf-8')]
    sft = [json.loads(l)['conversations'] for l in open(os.path.join(DS, 'sft_en_val.jsonl'), encoding='utf-8')]
    for name, t in toks.items():
        lp = [len(t(x, add_special_tokens=False).input_ids) + 2 for x in pre]      # +2 = <|im_start|> ... <|im_end|>
        chats = [t.apply_chat_template(c, tokenize=False) for c in sft]
        ls = [len(t(c).input_ids) for c in chats]
        print(f'{name:>8}: pretrain {sum(map(len, pre)) / sum(lp):.2f} chars/token, {sum(x > 340 for x in lp) / len(lp):.1%} over 340 | '
              f'chat {sum(map(len, chats)) / sum(ls):.2f} chars/token, {sum(x > 768 for x in ls) / len(ls):.1%} over 768')
    s = "The mitochondria is the powerhouse of the cell."
    ids = toks['new'](s, add_special_tokens=False).input_ids
    print(f'{len(ids)} tokens: ' + '|'.join(toks['new'].decode([i]) for i in ids))


def install(out_dir):
    """Copy the new tokenizer into model/. The Chinese original goes to zh_archive/ first, but only if that
    folder has none yet, so re-running --install never overwrites the Chinese original with an English one."""
    zh = os.path.join(ZH_ARCHIVE, 'model')
    os.makedirs(zh, exist_ok=True)
    for f in FILES:
        if not os.path.exists(os.path.join(zh, f)) and os.path.exists(os.path.join(MODEL, f)):
            shutil.copyfile(os.path.join(MODEL, f), os.path.join(zh, f))
        shutil.copyfile(os.path.join(out_dir, f), os.path.join(MODEL, f))
    print(f'installed -> {MODEL} (original kept in {zh})')
    shutil.rmtree(out_dir)   # the build folder is now a duplicate of model/


def main():
    p = argparse.ArgumentParser(description='Train the English byte-level BPE tokenizer')
    p.add_argument('--n_pretrain', type=int, default=400000, help='pretrain_en rows to learn from')
    p.add_argument('--n_sft', type=int, default=150000, help='sft_en conversations to learn from')
    p.add_argument('--install', action='store_true', help='copy into model/ (the original is kept in zh_archive/model/)')
    a = p.parse_args()

    ref_dir = os.path.join(ZH_ARCHIVE, 'model')   # the original Chinese-heavy tokenizer, for the checks
    if not os.path.exists(os.path.join(ref_dir, 'tokenizer.json')):
        ref_dir = MODEL                          # first run ever: the original is still in model/
    train_tokenizer(english_texts(a.n_pretrain, a.n_sft), OUT)
    check(OUT, ref_dir)
    stats(OUT, ref_dir)
    if a.install:
        install(OUT)


if __name__ == '__main__':
    main()
