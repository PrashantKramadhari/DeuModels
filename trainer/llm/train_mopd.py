# MOPD (multi-teacher on-policy distillation), an experiment. The student writes its own answer to a prompt, then the
# specialist teacher for that kind of prompt scores the same text, and the student is moved towards the teacher's token
# probabilities. --kl picks the direction: forward = KL(teacher || student), covers everything the teacher finds likely;
# reverse = KL(student || teacher), drops what the teacher finds unlikely. Unlike train_distillation.py there is no ground-truth answer: the text being graded is the student's.
#   general: out/llm/full_sft        tool: out/llm/toolsft        medical: out/llm/full_sft + lora_medical
# The student starts from full_sft, so on the general prompts teacher == student at the first step (KL = 0).
# Writes out/llm/mopd_768.pth.
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # every default path is relative to the project root, like the other trainers

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import random
import warnings
from contextlib import nullcontext
import torch
from torch import optim
from model.llm import DeuConfig
from model.lora import apply_lora, load_lora
from dataset.llm.lm_dataset import SFTDataset
from trainer.common.rollout_engine import TorchRolloutEngine
from trainer.common.trainer_utils import Logger, setup_seed, init_model, resolve_dtype
from trainer.common.train_monitor import TrainMonitor
from trainer.llm.train_distillation import distillation_loss

warnings.filterwarnings('ignore')


def load_teachers(config):
    teachers = {}
    for domain, weight in (('general', args.general_teacher), ('tool', args.tool_teacher), ('medical', args.general_teacher)):
        teacher, _ = init_model(config, weight, device=args.device)
        if domain == 'medical':
            apply_lora(teacher)
            load_lora(teacher, args.medical_lora)
        teachers[domain] = teacher.eval().requires_grad_(False)
    return teachers


# The prompt is the conversation up to the FIRST assistant turn, which the student then writes itself. For tool rows
# that first turn is the one that should contain the tool call.
def load_prompts(path, tokenizer):
    ds = SFTDataset(path, tokenizer)
    prompts = []
    for row in ds.samples:
        messages = row['conversations']
        first = next((i for i, m in enumerate(messages) if m['role'] == 'assistant'), None)
        if first:
            prompts.append(ds.create_chat_prompt(messages[:first]) + f'{tokenizer.bos_token}assistant\n')
    return prompts


def train_step(domain, prompts, model, teachers, engine, tokenizer, autocast_ctx):
    inputs = tokenizer(prompts, return_tensors='pt', padding=True, padding_side='left', add_special_tokens=False,
                       return_token_type_ids=False).to(args.device)
    prompt_ids = inputs['input_ids'][:, -args.max_seq_len:]
    attention_mask = inputs['attention_mask'][:, -args.max_seq_len:]

    # 1) On-policy: the current student writes the answers.
    model.eval()
    rollout = engine.rollout(prompt_ids, attention_mask, num_generations=1, max_new_tokens=args.max_gen_len, temperature=0.8)
    model.train()
    ids, answer = rollout.output_ids, rollout.completion_ids
    # Grade answer tokens up to and including the first <|im_end|>; what follows it is padding.
    ended = (answer == tokenizer.eos_token_id).int().cumsum(dim=1)
    graded = (ended - (answer == tokenizer.eos_token_id).int()) == 0
    full_mask = torch.cat([attention_mask, graded.long()], dim=1)
    # The logits at position p predict token p+1, so the answer is predicted from the last prompt token onwards.
    start = prompt_ids.size(1) - 1

    # 2) Student (with gradients) and this domain's teacher read the same text.
    with autocast_ctx:
        student_logits = model(ids, attention_mask=full_mask).logits[:, start:-1, :][graded]
        with torch.no_grad():
            teacher_logits = teachers[domain](ids, attention_mask=full_mask).logits[:, start:-1, :][graded]

    # 3) Move the student towards the teacher.
    loss = distillation_loss(student_logits.float(), teacher_logits.float(), temperature=args.temperature, direction=args.kl)
    agree = (student_logits.argmax(-1) == teacher_logits.argmax(-1)).float().mean().item()
    return loss, agree, int(graded.sum()), rollout.completions


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DeuModels MOPD (multi-teacher on-policy distillation)')
    parser.add_argument('--save_dir', type=str, default='out/llm', help='Model save directory')
    parser.add_argument('--save_weight', type=str, default='mopd', help='Prefix of saved weights')
    parser.add_argument('--epochs', type=int, default=1, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Prompts per step (all from one domain)')
    parser.add_argument('--learning_rate', type=float, default=5e-6, help='Learning rate')
    parser.add_argument('--temperature', type=float, default=1.5, help='Distillation temperature')
    parser.add_argument('--kl', type=str, default='forward', choices=['forward', 'reverse'], help='KL direction')
    parser.add_argument('--max_seq_len', type=int, default=768, help='Prompt tokens kept')
    parser.add_argument('--max_gen_len', type=int, default=256, help='Longest answer the student writes')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clipping threshold')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', help='Training device')
    parser.add_argument('--dtype', type=str, default='bfloat16', help='Mixed precision type')
    parser.add_argument('--log_interval', type=int, default=10, help='Logging interval')
    parser.add_argument('--save_interval', type=int, default=200, help='Model save interval')
    parser.add_argument('--general_data', type=str, default='dataset/llm/sft_en.jsonl', help='General prompts')
    parser.add_argument('--tool_data', type=str, default='dataset/llm/toolsft_mix_en.jsonl', help='Tool prompts')
    parser.add_argument('--medical_data', type=str, default='dataset/llm/lora_medical_en.jsonl', help='Medical prompts')
    parser.add_argument('--from_weight', type=str, default='full_sft', help='Student initial weights')
    parser.add_argument('--general_teacher', type=str, default='full_sft', help='General teacher (also the LoRA base)')
    parser.add_argument('--tool_teacher', type=str, default='toolsft', help='Tool teacher')
    parser.add_argument('--medical_lora', type=str, default='out/llm/lora_medical_768.pth', help='Medical LoRA file')
    parser.add_argument('--use_tb', type=int, default=1, choices=[0, 1], help='Log to TensorBoard under --tb_dir')
    parser.add_argument('--tb_dir', type=str, default='logs/tensorboard/llm', help='TensorBoard log folder')
    parser.add_argument('--debug_mode', action='store_true', help="Print each step's first prompt answer")
    args = parser.parse_args()

    setup_seed(42)
    os.makedirs(args.save_dir, exist_ok=True)
    args.dtype = resolve_dtype(args.dtype, args.device)
    device_type = 'cuda' if torch.device(args.device).type == 'cuda' else 'cpu'
    dtype = torch.bfloat16 if args.dtype == 'bfloat16' else torch.float16
    autocast_ctx = nullcontext() if device_type == 'cpu' else torch.cuda.amp.autocast(dtype=dtype)
    monitor = TrainMonitor(args.save_weight, args, log_root=args.tb_dir, resume=False) if args.use_tb else None

    config = DeuConfig()
    model, tokenizer = init_model(config, args.from_weight, device=args.device)
    teachers = load_teachers(config)
    engine = TorchRolloutEngine(model, tokenizer, device=args.device, autocast_ctx=autocast_ctx)
    data = {'general': load_prompts(args.general_data, tokenizer),
            'tool': load_prompts(args.tool_data, tokenizer),
            'medical': load_prompts(args.medical_data, tokenizer)}
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    step = 0
    for epoch in range(args.epochs):
        # One batch per domain in turn, until the smallest domain is used up.
        for prompts in data.values():
            random.shuffle(prompts)
        batches = min(len(p) for p in data.values()) // args.batch_size
        for b in range(batches):
            for domain, prompts in data.items():
                step += 1
                batch = prompts[b * args.batch_size:(b + 1) * args.batch_size]
                loss, agree, tokens, answers = train_step(domain, batch, model, teachers, engine, tokenizer, autocast_ctx)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

                if step % args.log_interval == 0:
                    calls = sum('<tool_call>' in a for a in answers)
                    Logger(f'step {step}/{args.epochs * batches * len(data)} [{domain}] kl: {loss.item():.4f}, '
                           f'top-1 agreement: {agree:.3f}, graded tokens: {tokens}, tool calls: {calls}/{len(answers)}')
                    if args.debug_mode:
                        Logger(f'  answer: {answers[0][:200]!r}')
                    if monitor:
                        monitor.log({f'{domain}/kl': loss.item(), f'{domain}/agreement': agree}, step=step)
                if step % args.save_interval == 0:
                    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()},
                               f'{args.save_dir}/{args.save_weight}_{config.hidden_size}.pth')

    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()},
               f'{args.save_dir}/{args.save_weight}_{config.hidden_size}.pth')
    Logger(f'saved {args.save_dir}/{args.save_weight}_{config.hidden_size}.pth')
