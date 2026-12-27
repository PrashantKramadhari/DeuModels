import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # every default path is relative to the project root
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer
from model.dllm import DeuModelsDLLMConfig, DeuModelsForMaskedDiffusion
from trainer.common.trainer_utils import setup_seed, get_model_params
warnings.filterwarnings('ignore')

def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    model = DeuModelsForMaskedDiffusion(DeuModelsDLLMConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
    ))
    moe_suffix = '_moe' if args.use_moe else ''
    ckp = f'./{args.save_dir}/{args.weight}_{args.hidden_size}{moe_suffix}.pth'
    model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)
    get_model_params(model, model.config)
    return model.half().eval().to(args.device), tokenizer

def main():
    parser = argparse.ArgumentParser(description="DeuModels DLLM inference & chat")
    parser.add_argument('--load_from', default='model', type=str, help="Model load path (model = native torch weights)")
    parser.add_argument('--save_dir', default='out/llm', type=str, help="Model weights directory")
    parser.add_argument('--weight', default='dllm', type=str, help="Weight name prefix (dllm, dllm_pt)")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes)")
    parser.add_argument('--max_new_tokens', default=256, type=int, help="Max generation length")
    parser.add_argument('--steps', default=32, type=int, help="Total denoising steps")
    parser.add_argument('--block_size', default=32, type=int, help="Tokens per block")
    parser.add_argument('--temperature', default=0.4, type=float, help="Sampling temperature, controls randomness (0-1, higher = more random)")
    parser.add_argument('--top_k', default=50, type=int, help="top-k sampling (keep the k most probable tokens)")
    parser.add_argument('--historys', default=0, type=int, help="Number of history turns to carry (must be even, 0 = no history)")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="Device")
    args = parser.parse_args()
    
    prompts = [
        'Please introduce yourself',
        'Recommend a good science fiction movie',
        'How can I quickly learn a new programming language?'
    ]
    
    conversation = []
    model, tokenizer = init_model(args)
    input_mode = int(input('[0] Auto test\n[1] Manual input\n'))
    
    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('�: '), '')
    for prompt in prompt_iter:
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0: print(f'💬: {prompt}')
        conversation = conversation[-args.historys:] if args.historys else []
        conversation.append({"role": "user", "content": prompt})

        inputs = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

        generated = model.generate(
            inputs=inputs["input_ids"],
            max_new_tokens=args.max_new_tokens,
            steps=args.steps,
            block_size=args.block_size,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_ids = generated[0, inputs['input_ids'].shape[1]:].tolist()
        if tokenizer.eos_token_id in gen_ids:
            gen_ids = gen_ids[:gen_ids.index(tokenizer.eos_token_id)]
        response = tokenizer.decode(gen_ids, skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        print(f'🧠: {response}\n')

if __name__ == "__main__":
    main()
