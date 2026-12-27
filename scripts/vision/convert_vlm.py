import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # every default path is relative to the project root
import torch
import transformers
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
from model.vision import DeuVLM, VLMConfig

warnings.filterwarnings('ignore', category=UserWarning)


def convert_torch2transformers_deumodels(torch_path, transformers_path, dtype=torch.bfloat16):
    VLMConfig.register_for_auto_class()
    DeuVLM.register_for_auto_class("AutoModelForCausalLM")
    lm_model = DeuVLM(lm_config, vision_model_path="model/pretrained/siglip2-base-p32-256-ve")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    lm_model = lm_model.to(dtype)  # convert model weight precision
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'Model params: {model_params / 1e6} million = {model_params / 1e9} B (Billion)')
    del lm_model.vision_encoder
    lm_model.save_pretrained(transformers_path, safe_serialization=False)
    tokenizer = AutoTokenizer.from_pretrained('model/')
    tokenizer.save_pretrained(transformers_path)
    # Explicitly write tie_word_embeddings (save_pretrained skips fields equal to defaults)
    config_path = os.path.join(transformers_path, "config.json")
    config = json.load(open(config_path, 'r', encoding='utf-8'))
    config['tie_word_embeddings'] = True
    # ======= transformers-5.0 backward-compatible style for older versions =======
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path = os.path.join(transformers_path, "tokenizer_config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; config.pop('rope_parameters', None)
    json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"Model saved in Transformers-DeuModels-V format: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path):
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    torch.save(model.state_dict(), torch_path)
    print(f"Model saved in PyTorch format: {torch_path}")


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Convert out/vision/<weight>_768.pth to transformers format in eval_out/vision/hf/<weight>_768')
    ap.add_argument('--weight', default='sft_vlm'); ap.add_argument('--use_moe', default=0, type=int, choices=[0, 1])
    a = ap.parse_args()
    lm_config = VLMConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=8192, use_moe=bool(a.use_moe))
    name = f"{a.weight}_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}"
    convert_torch2transformers_deumodels(f"out/vision/{name}.pth", f"eval_out/vision/hf/{name}")
