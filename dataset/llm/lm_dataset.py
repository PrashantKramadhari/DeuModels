# PyTorch Dataset classes: they turn one row of a .jsonl file into the tensors a trainer feeds the model.
#   PretrainDataset  {"text"}                    -> (input_ids, labels)       every token is learned
#   SFTDataset       {"conversations"}           -> (input_ids, labels)       only assistant tokens are learned
#   DPODataset       {"chosen", "rejected"}      -> both conversations + masks of their assistant tokens
#   RLAIFDataset     {"conversations"}           -> a prompt string; the RL trainer lets the model write the answer
#   AgentRLDataset   {"conversations", "gt"}     -> messages + tool definitions + ground-truth answer
# Files are read with Hugging Face `datasets` (load_dataset('json')), which memory-maps them through an Arrow cache in
# $HF_DATASETS_CACHE, so a 1.2 GB file does not have to fit in RAM.
from torch.utils.data import Dataset
import torch
import json
import os
import random
from datasets import load_dataset, Features, Sequence, Value
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Light data augmentation for chat data. Tool-use conversations are returned untouched (their system message carries
# the tool definitions); otherwise, with probability add_system_ratio (20 %), a random system prompt is put in front
# so the model learns to work both with and without one.
def pre_processing_chat(conversations, add_system_ratio=0.2):
    # tool use data is kept intact without processing
    if any(conv.get('tools') for conv in conversations): return conversations

    SYSTEM_PROMPTS = [
        "You are a knowledgeable AI assistant. Do your best to give the user accurate information.",
        "You are DeuModels, a compact but useful language model.",
        "You are a professional AI assistant. Please give helpful, valuable answers.",
        "You are DeuModels. Do your best to help the user solve their problem.",
        "You are a reliable AI. Please give accurate answers.",
        "You are a helpful AI assistant.",
        "You are deumodels, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are deumodels, a small but useful language model."
    ]
    # Probabilistically add system
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

# The chat template writes an empty '<think>\n\n</think>\n\n' block for answers without reasoning. Removing it 80 % of
# the time teaches the model both formats: answering directly, and answering after a (possibly empty) think block.
def post_processing_chat(prompt_content, empty_think_ratio=0.2, remove_empty_think=None):
    # Remove empty think tags with 80% probability
    if '<think>\n\n</think>\n\n' in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content

# Pretraining data: plain text, the model learns to predict every next token.
class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # Arrow-backed table; rows are read lazily from the cache when __getitem__ asks for them.
        self.samples = load_dataset('json', data_files=data_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        # Tokenize without special tokens, leaving room for the two we add: <|im_start|> text <|im_end|>.
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False, max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        # Pad to a fixed length so samples stack into one [batch, max_length] tensor.
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = input_ids.clone()
        # Padding positions get label -100 = 'ignore' in cross-entropy, so the model is not trained to predict
        # padding.
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels


# Chat (SFT) data. Each sample is a list of messages; only the assistant's replies get real labels, so the model
# learns to answer, not to imitate the user.
class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # Explicit schema so every row has the same columns even when optional fields (tools, reasoning) are missing.
        features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string')}]})
        self.samples = load_dataset('json', data_files=jsonl_path, split='train', features=features)
        # Token sequences that mark where an assistant reply starts ('<|im_start|>assistant\n') and ends
        # ('<|im_end|>\n').
        # generate_labels searches for them to find the spans to learn.
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    # Turn the message list into one string with the tokenizer's chat template. Tool definitions (stored as JSON text
    # in
    # the system message) and tool calls are parsed back into Python objects first, because the template expects them.
    def create_chat_prompt(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools
        )

    # Build labels: -100 everywhere except inside each assistant reply (from after '<|im_start|>assistant\n' up to and
    # including '<|im_end|>\n'), where the label is the token itself. Learning the end marker teaches the model when
    # to stop.
    def generate_labels(self, input_ids):
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        # conversation -> (maybe add system prompt) -> chat-template string -> (maybe drop empty think) -> tokens.
        sample = self.samples[index]
        conversations = pre_processing_chat(sample['conversations'])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        # Truncate to max_length, then pad; labels are derived from the padded ids.
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        # Uncomment to see, token by token, which positions are learned (label != -100).
        # # === debug print ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


# Preference data for DPO: the same prompt with a better ('chosen') and a worse ('rejected') answer. The trainer
# compares how likely the model finds each answer, so both are returned with masks of their assistant tokens.
class DPODataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=4096):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        self.samples = load_dataset('json', data_files=file_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        chosen = sample['chosen']  # a list containing several {role, content}
        rejected = sample['rejected']  # same as above
        chosen_prompt = self.tokenizer.apply_chat_template(
            chosen, tokenize=False, add_generation_prompt=False
        )

        rejected_prompt = self.tokenizer.apply_chat_template(
            rejected, tokenize=False, add_generation_prompt=False
        )
        # The same coin flip is used for both answers so they are formatted identically.
        remove_empty_think = random.random() > 0.2
        chosen_prompt = post_processing_chat(chosen_prompt, remove_empty_think=remove_empty_think)
        rejected_prompt = post_processing_chat(rejected_prompt, remove_empty_think=remove_empty_think)
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        chosen_input_ids = chosen_encoding['input_ids']
        chosen_loss_mask = self.generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)
        # Pre-shifted for next-token prediction: x = tokens[:-1] is the input, y = tokens[1:] is what should come
        # next,
        # and mask says which y positions belong to the assistant's answer.
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    # 1 for tokens inside assistant replies, 0 elsewhere (same search as SFTDataset.generate_labels).
    def generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


# Prompts for reinforcement learning (GRPO / PPO). The last message (the reference answer) is dropped: the model
# writes its own answer during training and a reward model scores it.
class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024, thinking_ratio=0.5):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio  # enable with probability: thinking
        self.samples = load_dataset('json', data_files=jsonl_path, split='train')
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        conversations = pre_processing_chat(conversations)
        # With probability thinking_ratio the template opens a <think> block, so the model practises answering both
        # with
        # and without reasoning.
        use_thinking = random.random() < self.thinking_ratio
        return self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            # add_generation_prompt=True ends the string with '<|im_start|>assistant\n', i.e. it is the model's turn.
            add_generation_prompt=True
        )
    def __getitem__(self, index):
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': ""
        }

# Prompts for tool-use RL. Each row has the conversation (with tool definitions in the system message) and 'gt', the
# ground-truth answer the reward function checks the model's final reply against.
class AgentRLDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))

    def __len__(self):
        return len(self.samples)

    def parse_conversations(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            messages.append(message)
        # All messages except the last (the reference answer), plus the parsed tool list.
        return messages[:-1], tools

    def __getitem__(self, index):
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample['conversations'])
        return {'messages': messages, 'tools': tools, 'gt': sample['gt']}


if __name__ == "__main__":
    pass
