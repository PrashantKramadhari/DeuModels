"""Describe the test images in dataset/vision/eval_images with the vision model (out/vision/<weight>_768.pth).
    python scripts/vision/eval_vlm.py                      # sft_vlm
    python scripts/vision/eval_vlm.py --weight pretrain_vlm
"""
import sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # every default path is relative to the project root
import time
import argparse
import os
import warnings
import torch
import random
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.vision import DeuVLM, VLMConfig
from trainer.common.trainer_utils import setup_seed
from trainer.vision.vision_utils import get_model_params
warnings.filterwarnings('ignore')

def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from, trust_remote_code=True)
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = f'{args.save_dir}/{args.weight}_{args.hidden_size}{moe_suffix}.pth'
        model = DeuVLM(
            VLMConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe)),
            vision_model_path="model/pretrained/siglip2-base-p32-256-ve"
        )
        state_dict = torch.load(ckp, map_location=args.device)
        model.load_state_dict({k: v for k, v in state_dict.items() if 'mask' not in k}, strict=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
        model.vision_encoder, model.processor = DeuVLM.get_vision_model("model/pretrained/siglip2-base-p32-256-ve")
    get_model_params(model, model.config)
    model = model.eval()
    if "cuda" in args.device: model = model.half()
    return model.to(args.device), tokenizer, model.processor


def main():
    parser = argparse.ArgumentParser(description="DeuModels-V Chat")
    parser.add_argument('--load_from', default='model', type=str, help="Model load path (model = native torch weights, other path = transformers format)")
    parser.add_argument('--save_dir', default='out/vision', type=str, help="Model weights directory")
    parser.add_argument('--weight', default='sft_vlm', type=str, help="Weight name prefix (pretrain_vlm, sft_vlm)")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes)")
    parser.add_argument('--max_new_tokens', default=512, type=int, help="Max generation length")
    parser.add_argument('--temperature', default=0.7, type=float, help="Sampling temperature, controls randomness (0-1, higher = more random)")
    parser.add_argument('--top_p', default=0.85, type=float, help="nucleus sampling threshold (0-1)")
    parser.add_argument('--image_dir', default='dataset/vision/eval_images/', type=str, help="Test image directory")
    parser.add_argument('--show_speed', default=1, type=int, help="Show decode speed (tokens/s)")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="Device")
    parser.add_argument('--open_thinking', default=0, type=int, help="Enable adaptive thinking (0=no, 1=yes)")
    args = parser.parse_args()
    
    model, tokenizer, preprocess = init_model(args)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    # Auto-test all images in image_dir
    prompt = "<image>\nPlease describe the main objects and scene in this image."
    # prompt = "<image>\nPlease illustrate the image through your words."
    for image_file in sorted(os.listdir(args.image_dir)):
        if image_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            setup_seed(random.randint(1, 31415926))
            image_path = os.path.join(args.image_dir, image_file)
            image = Image.open(image_path).convert('RGB')
            pixel_values = {k: v.to(args.device) for k, v in DeuVLM.image2tensor(image, preprocess).items()}
            
            messages = [{"role": "user", "content": prompt.replace('<image>', model.config.image_special_token * model.config.image_token_len)}]
            inputs_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, open_thinking=bool(args.open_thinking))
            inputs = tokenizer(inputs_text, return_tensors="pt", truncation=True).to(args.device)
            
            print(f'[Image]: {image_file}')
            print(f"💬: {repr(prompt)}")
            print('🤖: ', end='')
            st = time.time()
            generated_ids = model.generate(
                inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                top_p=args.top_p, temperature=args.temperature, pixel_values=pixel_values
            )
            gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
            print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s\n\n') if args.show_speed else print('\n\n')

if __name__ == "__main__":
    main()
