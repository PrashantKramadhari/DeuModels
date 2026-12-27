import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # every default path is relative to the project root
import json
import torch
import transformers
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM
from model.omni import DeuOmni, OmniConfig

warnings.filterwarnings('ignore', category=UserWarning)


def convert_torch2transformers(torch_path, transformers_path, lm_config, dtype=torch.bfloat16):
    OmniConfig.register_for_auto_class()
    DeuOmni.register_for_auto_class("AutoModelForCausalLM")
    model = DeuOmni(lm_config, audio_encoder_path="model/pretrained/SenseVoiceSmall", vision_model_path="model/pretrained/siglip2-base-p32-256-ve")
    state_dict = torch.load(torch_path, map_location='cpu')
    model.load_state_dict(state_dict, strict=False)
    model = model.to(dtype)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'Model params: {params:.2f}M')
    del model.audio_encoder
    del model.vision_encoder
    model.save_pretrained(transformers_path, safe_serialization=False)
    tokenizer = AutoTokenizer.from_pretrained('model/')
    tokenizer.save_pretrained(transformers_path)
    config_path = os.path.join(transformers_path, "config.json")
    config = json.load(open(config_path, 'r', encoding='utf-8'))
    config['tie_word_embeddings'] = True
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path = os.path.join(transformers_path, "tokenizer_config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; config.pop('rope_parameters', None)
    json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"Saved in Transformers format: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path):
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    torch.save(model.state_dict(), torch_path)
    print(f"Saved in PyTorch format: {torch_path}")


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Convert out/omni/<weight>_768.pth to transformers format in eval_out/omni/hf/<weight>_768')
    ap.add_argument('--weight', default='sft_omni'); ap.add_argument('--use_moe', default=0, type=int, choices=[0, 1])
    a = ap.parse_args()
    lm_config = OmniConfig(hidden_size=768, num_hidden_layers=8, use_moe=bool(a.use_moe))
    name = f"{a.weight}_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}"
    convert_torch2transformers(f"out/omni/{name}.pth", f"eval_out/omni/hf/{name}", lm_config)
